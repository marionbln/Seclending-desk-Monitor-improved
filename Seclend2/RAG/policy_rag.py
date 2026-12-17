"""Petit RAG sur les règles du desk : trouver le bon passage, répondre avec, et mesurer si la recherche marche."""
# RAG = Retrieval-Augmented Generation
#   1. on cherche les bons passages dans nos documents (retrieval)
#   2. on les donne au LLM (augmented)
#   3. le LLM répond à partir de ces passages, pas de sa mémoire (generation)
# Les étapes dans ce fichier :
#   étape 0 : les documents      -> dossier policies/ (5 fichiers .md)
#   étape 1 : extraction         -> load_chunks lit les fichiers
#   étape 2 : chunking           -> load_chunks coupe en sections
#   étape 3 : indexation         -> __init__ des 2 retrievers (texte -> vecteurs)
#   étape 4 : retrieval          -> search() des 2 retrievers (top 3 passages)
#   étape 5 : génération         -> ask_llm() + answer() (Llama en local via Ollama, répond en citant, ou "I don't know")
#   étape 6 : évaluation         -> EVAL_SET + evaluate() (hit rate et MRR)
# Tout tourne en local : aucun document n'est envoyé sur internet (comme un RAG "on-premise")

import json  # pour parler à Ollama (il échange des messages au format JSON)
import re  # pour trouver les [1], [2] dans la réponse du LLM
import urllib.request  # pour envoyer la question à Ollama (bibliothèque standard, rien à installer)
from pathlib import Path  # pour manipuler les chemins de fichiers proprement (marche sur Windows et Mac)

import numpy as np  # calculs sur les tableaux de nombres (scores, tri)
from sklearn.feature_extraction.text import TfidfVectorizer  # transforme du texte en vecteurs de mots pondérés

# le dossier policies/ qui est à côté de ce fichier
#   __file__ : le chemin de ce fichier, .parent : son dossier, / "policies" : on ajoute le sous-dossier
POLICY_DIR = Path(__file__).parent / "policies"
# le LLM local : Ollama tourne sur ton PC et répond à cette adresse
#   llama3.2 = petit modèle de Meta (~2 Go), installé avec : ollama pull llama3.2
OLLAMA_URL = "http://localhost:11434/api/generate"
LOCAL_MODEL = "llama3.2"
IDK = "I don't know"  # la phrase de refus, utilisée à plusieurs endroits


# ---------- ÉTAPES 1 ET 2 : EXTRACTION + CHUNKING ----------
def load_chunks(folder=POLICY_DIR):
    """Un chunk par section '## ', en gardant le nom du document et de la section."""
    chunks = []  # liste vide où on range tous les morceaux
    # glob("*.md") : tous les fichiers .md du dossier ; sorted : toujours dans le même ordre
    for path in sorted(folder.glob("*.md")):
        # extraction : on lit le fichier en texte (facile ici, c'est du markdown propre ; avec un PDF ce serait bien plus dur)
        text = path.read_text(encoding="utf-8")
        # le titre = la 1re ligne sans le "# " (ex: "# Collateral policy" -> "Collateral policy")
        title = text.splitlines()[0].lstrip("# ").strip()
        # chunking : on coupe à chaque "## " ; [1:] enlève ce qui est avant la 1re section (le titre)
        for part in text.split("\n## ")[1:]:
            # partition("\n") coupe à la 1re fin de ligne : avant = nom de section, après = contenu
            section, _, body = part.partition("\n")
            chunks.append({
                # identifiant unique, ex: "collateral#margin-call" (sert à l'évaluation pour savoir si on a trouvé le bon)
                "id": f"{path.stem}#{section.strip().lower().replace(' ', '-')}",
                # ce qu'on montre à l'utilisateur comme source, ex: "Collateral policy > Margin call"
                "source": f"{title} > {section.strip()}",
                # le texte du chunk ; on colle le titre et la section devant pour que le morceau sache de quoi il parle
                # (sinon "If cover falls below 102%..." tout seul ne dit pas que c'est sur le collateral)
                "text": f"{title}. {section.strip()}. {body.strip()}",
            })
    return chunks  # ici : 14 chunks pour 5 documents


# ---------- ÉTAPES 3 ET 4 : INDEXATION + RETRIEVAL (méthode 1 : mots-clés) ----------
class KeywordRetriever:
    """Méthode de base : TF-IDF, on compare les mots eux-mêmes."""
    # TF  = combien de fois le mot apparaît dans le chunk
    # IDF = est-ce que le mot est rare ? un mot rare ("collateral") compte plus qu'un mot partout ("loan")
    # limite : il ne comprend pas le sens, "security" et "collateral" sont 2 mots différents pour lui

    def __init__(self, chunks):
        # indexation : on prépare les vecteurs une seule fois au début
        self.chunks = chunks
        # stop_words="english" : on ignore les mots vides (the, is, a...)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        # fit : apprend le vocabulaire ; transform : chaque chunk devient un vecteur (une ligne de la matrice)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, question, k=3):
        # retrieval : la question devient un vecteur avec le même vocabulaire
        # @ = produit matriciel -> un score par chunk (plus il est haut, plus ils ont de mots importants en commun)
        # toarray().ravel() : remet ça en une simple liste de 14 scores
        scores = (self.matrix @ self.vectorizer.transform([question]).T).toarray().ravel()
        # argsort(-scores) : les positions triées du meilleur au pire ; [:k] garde les 3 premiers
        top = np.argsort(-scores)[:k]
        # on renvoie des paires (chunk, score)
        return [(self.chunks[i], float(scores[i])) for i in top]


# ---------- ÉTAPES 3 ET 4 : INDEXATION + RETRIEVAL (méthode 2 : le sens) ----------
class EmbeddingRetriever:
    """Recherche par le sens avec un modèle sentence-transformers en local (marche hors ligne une fois téléchargé)."""
    # embedding = un texte transformé en 384 nombres qui représentent son sens
    # 2 phrases qui disent la même chose avec d'autres mots -> vecteurs proches
    # c'est pour ça qu'il trouve "security" = "collateral", ce que TF-IDF rate

    def __init__(self, chunks, model_name="all-MiniLM-L6-v2"):
        # importé ici : si la bibliothèque n'est pas installée, seul ce retriever plante, le reste marche
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        # charge le modèle (téléchargé la 1re fois, ~90 Mo, ensuite il reste sur le PC)
        self.model = SentenceTransformer(model_name)
        # indexation : chaque chunk devient un vecteur
        # normalize_embeddings=True : tous les vecteurs ont une longueur de 1, ça simplifie le calcul du score
        self.vectors = self.model.encode([c["text"] for c in chunks], normalize_embeddings=True)

    def search(self, question, k=3):
        # retrieval : la question devient un vecteur aussi ([0] car encode renvoie une liste)
        q = self.model.encode([question], normalize_embeddings=True)[0]
        # similarité cosinus : vu que les vecteurs sont normalisés, c'est juste un produit
        # proche de 1 = même sens, proche de 0 = rien à voir
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]  # les 3 meilleurs, comme pour TF-IDF
        return [(self.chunks[i], float(scores[i])) for i in top]


# ---------- ÉTAPE 5 : GÉNÉRATION ----------
def ask_llm(prompt):
    """Envoie le prompt à Llama qui tourne en local (Ollama). Renvoie sa réponse, ou None si Ollama n'est pas lancé."""
    # le message envoyé : quel modèle, quel texte, et stream=False pour recevoir la réponse d'un coup
    # temperature 0 : le modèle choisit toujours le mot le plus probable -> réponses stables d'une fois à l'autre
    data = json.dumps({
        "model": LOCAL_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }).encode("utf-8")
    request = urllib.request.Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    try:
        # timeout 120 s : un petit modèle sur un PC sans carte graphique peut mettre quelques secondes
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())["response"].strip()  # le texte écrit par le modèle
    except Exception:
        return None  # Ollama pas installé, pas lancé, ou modèle pas téléchargé -> on fera sans LLM


def answer(question, retriever, k=3, min_score=0.2):
    """Renvoie (réponse, sources). Dit qu'il ne sait pas quand rien de pertinent n'est trouvé."""
    # on cherche les 3 meilleurs passages et on ne garde que ceux avec un score >= 0.2
    hits = [(c, s) for c, s in retriever.search(question, k) if s >= min_score]
    # aucun passage assez proche -> on n'invente rien, on dit qu'on ne sait pas
    # (c'est ce qui se passe pour "What is the capital of France?")
    # attention : le même seuil 0.2 pour TF-IDF et embeddings, alors que leurs scores n'ont pas la même échelle
    if not hits:
        return f"{IDK}: no policy covers this question.", []

    # "augmented" du RAG : on numérote les passages [1], [2], [3] pour les mettre dans le prompt
    passages = "\n".join(f"[{i + 1}] {c['text']}" for i, (c, _) in enumerate(hits))
    sources = [c["source"] for c, _ in hits]  # les sources qu'on affichera

    # consigne stricte : seulement les passages, citer les sources, sinon "I don't know"
    prompt = (
        "Answer the question using ONLY the passages below. Cite them as [1], [2]... "
        f"If they do not contain the answer, reply exactly: {IDK}.\n\n"
        f"{passages}\n\nQuestion: {question}"
    )
    text = ask_llm(prompt)

    if text:
        # le modèle dit lui-même que les passages ne répondent pas -> on respecte son refus
        if text.startswith(IDK):
            return f"{IDK}: the passages do not answer this.", []
        # on récupère tous les numéros cités, ex: "... [1] et [3]" -> {1, 3}
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        # on garde la réponse seulement si elle cite quelque chose, et seulement des passages qu'on lui a donnés
        # (s'il cite [7] alors qu'on a donné 3 passages, il invente -> on jette)
        # limite : citer [1] ne prouve pas que la phrase vient vraiment de [1] -> c'est ce que mesurerait RAGAS
        if cited and cited <= set(range(1, len(hits) + 1)):
            return text, sources

    # plan B (pas d'Ollama, ou réponse pas fiable) : on montre le meilleur passage tel quel, avec sa source
    best = hits[0][0]
    return f"{best['text']} (source: {best['source']})", sources


# ---------- ÉTAPE 6 : ÉVALUATION ----------
# Les questions de test, avec la section qui contient la réponse.
# Formulées exprès avec d'autres mots que les documents, sinon le test serait trop facile
# (ex: "security" au lieu de "collateral", "AGM" au lieu de "shareholder meeting")
EVAL_SET = [
    ("What happens if a borrower's cover drops under the minimum?", "collateral#margin-call"),
    ("How much security must a borrower post for a loan?", "collateral#minimum-margin"),
    ("What if the borrower never tops up the margin?", "collateral#default"),
    ("Who signs off on a fee that is far from the market?", "fees#off-market-fees"),
    ("How is the money shared with the owner of the shares?", "fees#revenue-split"),
    ("How fast must borrowed shares come back after we ask for them?", "recalls#settlement-time"),
    ("Can we get our stock back to vote at the AGM?", "recalls#when-to-recall"),
    ("The borrower is late returning the stock, what can we do?", "recalls#late-return"),
    ("Why are some stocks so expensive to borrow?", "specials#definition"),
    ("Can we lend more shares than clients made available?", "limits#lendable-quantity"),
    ("What do we do with very old loans?", "limits#old-loans"),
    ("Is there a cap on how much we lend to one hedge fund?", "limits#counterparty-limits"),
]


def evaluate(retriever, k=3):
    """Hit rate@k : la bonne section est-elle dans le top k ? MRR : à quelle place elle arrive ?"""
    # on n'évalue que la recherche (étape 4), pas la réponse du LLM : pas besoin de LLM pour ça,
    # on compare juste l'id trouvé avec l'id attendu
    hits, reciprocal_ranks, misses = 0, [], []
    for question, expected in EVAL_SET:
        # les ids des 3 chunks trouvés, ex: ["collateral#margin-call", "collateral#default", ...]
        ids = [c["id"] for c, _ in retriever.search(question, k)]
        if expected in ids:
            hits += 1  # trouvé dans le top 3
            # rang réciproque : 1re place -> 1, 2e -> 1/2, 3e -> 1/3 (index commence à 0, d'où le + 1)
            reciprocal_ranks.append(1 / (ids.index(expected) + 1))
        else:
            reciprocal_ranks.append(0.0)  # pas trouvé -> 0 point
            misses.append(question)       # on note la question ratée pour comprendre pourquoi
    # hit rate = trouvées / total ; MRR = moyenne des rangs réciproques (1 = toujours en 1re place)
    return {"hit_rate": hits / len(EVAL_SET), "mrr": float(np.mean(reciprocal_ranks)), "misses": misses}


# Ne s'exécute que si on lance ce fichier directement (python policy_rag.py)
if __name__ == "__main__":
    chunks = load_chunks()  # étapes 1 et 2
    # nombre de chunks, et nombre de documents (la partie avant le # de chaque id, sans doublons grâce au set)
    print(f"{len(chunks)} chunks from {len({c['id'].split('#')[0] for c in chunks})} documents\n")

    # dictionnaire {nom: retriever} pour comparer les 2 méthodes de la même façon
    retrievers = {"keywords (TF-IDF)": KeywordRetriever(chunks)}
    try:
        retrievers["embeddings (MiniLM)"] = EmbeddingRetriever(chunks)
    except Exception as err:
        # si sentence-transformers n'est pas installé, on continue avec TF-IDF seul
        print(f"Embeddings skipped: {err}\n")

    # étape 6 : même test pour chaque méthode -> on peut comparer avec des chiffres
    # mes résultats : TF-IDF 83 % / MRR 0.78, embeddings 92 % / MRR 0.79
    for name, retriever in retrievers.items():
        result = evaluate(retriever)
        print(f"{name}: hit rate@3 = {result['hit_rate']:.0%}, MRR = {result['mrr']:.2f}")
        for q in result["misses"]:
            print(f"   missed: {q}")

    # petite démo avec la dernière méthode de la liste (les embeddings si dispo)
    # 1re question : doit trouver la règle ; 2e : hors sujet, doit dire "I don't know"
    best = list(retrievers.values())[-1]

    # on vérifie d'abord si le LLM local répond, pour savoir ce qu'on va voir
    if ask_llm("Reply with the single word OK.") is None:
        print(f"\nLLM local indisponible : lance Ollama et fais 'ollama pull {LOCAL_MODEL}'.")
        print("En attendant, les réponses ci-dessous sont le meilleur passage trouvé, sans rédaction.")
    else:
        print(f"\nRéponses rédigées par {LOCAL_MODEL}, en local via Ollama.")

    for q in ["What should we do if collateral falls below 102%?",
              "How long does the borrower have to return shares after a recall?",
              "What is the capital of France?"]:
        text, sources = answer(q, best)
        print(f"\nQ: {q}\nA: {text}")
        if sources:
            print(f"   sources : {sources}")