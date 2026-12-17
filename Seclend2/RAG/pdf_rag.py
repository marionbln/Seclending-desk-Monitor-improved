"""RAG sur un vrai PDF : le règlement européen sur le prêt de titres (SFTR), en français.

Dans policy_rag.py les documents étaient du markdown propre. Ici c'est un vrai PDF de 34 pages.
Ce qui change : l'extraction et le nettoyage du texte (étape 1) et le découpage (étape 2).
La recherche et l'évaluation sont reprises de policy_rag.py.

Le test : est-ce que nettoyer le texte du PDF améliore la recherche ? On mesure avant / après.
"""
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader  # pip install pypdf
from sklearn.feature_extraction.text import TfidfVectorizer

from policy_rag import KeywordRetriever, EmbeddingRetriever  # je réutilise mon premier fichier

PDF_PATH = Path(__file__).parent / "pdfs" / "sftr.pdf"


# ---------- ÉTAPE 1 : EXTRACTION ----------
def extract_pages():
    # pypdf sort le texte de chaque page, mais avec des défauts (voir clean juste en dessous)
    return [page.extract_text() for page in PdfReader(PDF_PATH).pages]


# ---------- ÉTAPE 1 bis : NETTOYAGE ----------
# les défauts que j'ai vus en affichant le texte extrait :
#   - en bas de chaque page : "FR 23.12.2015 Journal officiel de l’Union européenne L 337/9"
#     puis les notes de bas de page "( 1 ) Directive 2014/65/UE..." -> du bruit au milieu du texte
#   - des mots coupés en fin de ligne : "contre-\npartie"
#   - les appels de note dans les phrases : "du Conseil (  1 ) ont recensé"
def clean(page):
    # on coupe la page au pied de page : le pied et les notes en dessous partent
    page = re.split(r"\nFR .*Journal officiel de l.Union européenne.*L 337/\d+", page)[0]
    page = re.sub(r"\s*\xad\s*\n?", "", page)    # recolle les mots coupés (\xad = trait d'union invisible)
    page = re.sub(r"\s*\(\s+\d+\s+\)", "", page)  # enlève les appels de note "(  1 )"
    return page


# ---------- ÉTAPE 2 : DÉCOUPAGE ----------
def make_chunks(text):
    """Un chunk par article. On coupe à chaque ligne "Article 1", "Article 2"...
    Limites : le texte avant l'article 1 (les considérants) est ignoré, et l'annexe finit collée à l'article 33."""
    chunks = []
    # re.split avec des parenthèses garde le numéro trouvé : [avant, "premier", texte, "2", texte, ...]
    parts = re.split(r"\nArticle (premier|\d+) *\n", text)
    for num, body in zip(parts[1::2], parts[2::2]):
        num = "1" if num == "premier" else num
        title = body.strip().splitlines()[0]  # la ligne après "Article 4" = son titre
        chunks.append({
            "id": f"article-{num}",
            "source": f"Article {num} : {title}",
            "text": f"Article {num}. {' '.join(body.split())}",  # split/join : enlève les retours à la ligne
        })
    return chunks


# ---------- ÉTAPES 3 et 4 : RECHERCHE ----------
# TF-IDF de policy_rag enlève les mots vides anglais ; ici il faut les mots vides français
FRENCH_STOP_WORDS = """au aux avec ce ces dans de des du elle en et il la le les leur lui ne nous on
ou par pas pour qu que qui sa se ses son sur un une est sont été être ont cette dont lorsque""".split()


class FrenchKeywordRetriever(KeywordRetriever):
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words=FRENCH_STOP_WORDS)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])
    # search() vient de KeywordRetriever, rien à changer


# MiniLM de policy_rag est entraîné sur de l'anglais -> ici un modèle multilingue (dont le français)
MULTILINGUAL = "paraphrase-multilingual-MiniLM-L12-v2"


# ---------- ÉTAPE 6 : ÉVALUATION ----------
# questions écrites avec mes mots, et l'article qui contient la réponse (vérifié dans le PDF)
EVAL_SET = [
    ("Combien de temps a-t-on pour déclarer un prêt de titres ?", "article-4"),
    ("Pendant combien d'années faut-il garder la trace d'une opération ?", "article-4"),
    ("Que veut dire prêter des titres au sens du règlement ?", "article-3"),
    ("Les banques centrales doivent-elles déclarer leurs opérations ?", "article-2"),
    ("À quelles conditions peut-on réutiliser le collatéral reçu ?", "article-15"),
    ("Quelle amende risque une entreprise qui ne déclare pas ses opérations ?", "article-22"),
    ("Qui peut consulter les données des référentiels centraux ?", "article-12"),
    ("Un référentiel installé hors de l'Union peut-il proposer ses services ?", "article-19"),
    ("À partir de quand le règlement s'applique-t-il ?", "article-33"),
    ("Que doit dire le prospectus d'un fonds sur le prêt de titres ?", "article-14"),
]


def evaluate(retriever, k=3):
    """Même calcul que dans policy_rag : hit rate@3 et MRR."""
    ranks = []
    for question, expected in EVAL_SET:
        ids = [c["id"] for c, _ in retriever.search(question, k)]
        ranks.append(1 / (ids.index(expected) + 1) if expected in ids else 0.0)
    hit_rate = sum(r > 0 for r in ranks) / len(ranks)
    return hit_rate, float(np.mean(ranks))


if __name__ == "__main__":
    pages = extract_pages()

    # le même PDF préparé de 2 façons : c'est la seule chose qui change entre les deux
    versions = {
        "sans nettoyage": make_chunks("\n".join(pages)),
        "avec nettoyage": make_chunks("\n".join(clean(p) for p in pages)),
    }

    for version, chunks in versions.items():
        print(f"{version} ({len(chunks)} articles)")
        retrievers = {"TF-IDF": FrenchKeywordRetriever(chunks)}
        try:
            retrievers["embeddings multilingues"] = EmbeddingRetriever(chunks, MULTILINGUAL)
        except Exception as err:
            print(f"   embeddings ignorés : {err}")
        for name, retriever in retrievers.items():
            hit_rate, mrr = evaluate(retriever)
            print(f"   {name:24} hit rate@3 = {hit_rate:.0%}   MRR = {mrr:.2f}")