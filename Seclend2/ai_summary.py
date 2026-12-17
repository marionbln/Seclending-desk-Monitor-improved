import json  # pour parler à Ollama (il échange des messages au format JSON)
import re  # pour trouver les nombres dans un texte
import urllib.request  # pour envoyer le prompt à Ollama (bibliothèque standard, rien à installer)

# le LLM local : Ollama tourne sur le PC et répond à cette adresse, rien ne part sur internet
#   llama3.2 = petit modèle de Meta (~2 Go), installé avec : ollama pull llama3.2
OLLAMA_URL = "http://localhost:11434/api/generate"
LOCAL_MODEL = "llama3.2"


def facts_from(summary, exceptions_count):
    """Les seuls chiffres que le LLM verra : arrondis, agrégés, aucun nom de client."""
    # float() et int() : on convertit en nombres Python "simples"
    # sans ça, pandas donne des np.float64(157.9) et c'est ce texte-là qui partirait dans le prompt
    # (le LLM pourrait recopier "64" et la vérification rejetterait la note)
    return {
        # valeur prêtée en millions (157 921 564 -> 157.9)
        "on_loan_notional_m": float(round(summary["on_loan_notional"] / 1e6, 1)),
        # utilisation en % (0.1539 -> 15.4)
        "utilisation_pct": float(round(100 * summary["utilisation_value"], 1)),
        # revenu du jour en milliers (5920 -> 5.9)
        "daily_fee_revenue_k": float(round(summary["daily_fee_revenue"] / 1e3, 1)),
        # nombre de specials, tel quel
        "specials": int(summary["specials"]),
        # part du revenu qui vient des specials, en %
        "specials_revenue_share_pct": float(round(100 * summary["specials_revenue_share"], 1)),
        # alertes par source : {"rule": 7, "model": 2} devient exceptions_rule=7, exceptions_model=2
        # le ** ajoute ces deux clés directement dans ce dictionnaire
        **{f"exceptions_{k}": int(v) for k, v in exceptions_count.items()},
    }


def template_summary(facts):
    """Le résumé sans IA : un texte fixe dans lequel on met les chiffres. Toujours juste."""
    # total des alertes, en additionnant toutes les clés qui commencent par "exceptions_"
    n_exc = sum(v for k, v in facts.items() if k.startswith("exceptions_"))
    # les {...} d'un f-string sont remplacés par les valeurs
    return (
        f"Book on loan: {facts['on_loan_notional_m']}m, utilisation {facts['utilisation_pct']}%. "
        f"Daily fee revenue {facts['daily_fee_revenue_k']}k, of which "
        f"{facts['specials_revenue_share_pct']}% from {facts['specials']} specials. "
        f"{n_exc} exceptions to review today."
    )


def numbers_are_grounded(text, facts):
    """Vrai si chaque nombre écrit dans le texte fait partie des chiffres fournis."""
    # les nombres autorisés : les valeurs des faits (un set, pour chercher vite)
    allowed = {float(v) for v in facts.values()}
    # on autorise aussi le total des alertes, que le LLM peut écrire
    allowed |= {float(sum(v for k, v in facts.items() if k.startswith("exceptions_")))}
    # tous les nombres du texte : des chiffres, avec éventuellement une partie décimale
    found = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
    # un seul nombre inconnu suffit pour refuser le texte
    return all(x in allowed for x in found)


def ask_llm(prompt, temperature=0.0):
    """Envoie le prompt à Llama en local (Ollama). Renvoie sa réponse, ou None si Ollama n'est pas lancé."""
    # temperature 0 : le modèle choisit toujours le mot le plus probable -> même note à chaque fois
    # temperature plus haute : plus de variété (utile pour tester la vérification sur plusieurs essais)
    data = json.dumps({
        "model": LOCAL_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }).encode("utf-8")
    request = urllib.request.Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    try:
        # timeout 120 s : un petit modèle sur un PC sans carte graphique peut mettre quelques secondes
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())["response"].strip()
    except Exception:
        return None  # Ollama pas installé, pas lancé, ou modèle pas téléchargé


def build_prompt(facts):
    # consigne stricte : seulement ces chiffres, aucun calcul, aucune invention
    return (
        "You write the morning note for a securities lending desk. Using ONLY these figures, "
        "write 3 short sentences for traders: book size and utilisation, where revenue comes "
        "from, and what needs review. Do not invent or compute new numbers.\n"
        f"Figures: {facts}"
    )


def ai_summary(facts, temperature=0.0):
    """Renvoie (texte, source) : source vaut "ai" si le texte du LLM est gardé, sinon "template"."""
    text = ask_llm(build_prompt(facts), temperature)

    # pas de LLM disponible : on repasse au texte fixe
    if text is None:
        return template_summary(facts), "template"

    # le LLM a écrit un chiffre qu'on ne lui a pas donné : on jette sa réponse
    if not numbers_are_grounded(text, facts):
        return template_summary(facts), "template"

    # tout est bon, on garde son texte (affiché comme brouillon à relire dans le rapport)
    return text, "ai"


if __name__ == "__main__":
    # petit essai quand on lance le fichier directement
    from data import make_inventory, make_loans
    from analytics import position_view, desk_summary
    from exceptions import all_exceptions

    inv = make_inventory()
    loans = make_loans(inv)
    summary = desk_summary(position_view(inv, loans))
    # nombre d'alertes par source, ex. {"rule": 7, "model": 2}
    counts = all_exceptions(inv, loans)["source"].value_counts().to_dict()

    facts = facts_from(summary, counts)
    print("Faits envoyés au LLM :", facts)
    print("Texte de secours     :", template_summary(facts))

    # la vérification doit accepter un texte juste et refuser un chiffre inventé
    print("Texte juste accepté   :", numbers_are_grounded("Revenue was 5.9k, utilisation 15.4%.", facts))
    print("Chiffre inventé refusé:", not numbers_are_grounded("Utilisation rose to 97.3% today.", facts))

    # la note du jour, rédigée par Llama en local (température 0 : réponse stable)
    text, source = ai_summary(facts)
    print(f"\nRésumé ({source}) :", text)

    # petit test de la vérification : 10 brouillons un peu différents (température 0.7)
    # combien Llama en écrit avec un chiffre inventé, et donc combien la vérification en bloque
    if ask_llm("Reply with the single word OK.") is None:
        print(f"\nLLM local indisponible : lance Ollama et fais 'ollama pull {LOCAL_MODEL}'.")
    else:
        n_tries, rejected = 10, 0
        for _ in range(n_tries):
            draft = ask_llm(build_prompt(facts), temperature=0.7)
            if draft is not None and not numbers_are_grounded(draft, facts):
                rejected += 1
                print("   rejeté :", draft[:150].replace("\n", " "))
        print(f"\nSur {n_tries} brouillons de {LOCAL_MODEL}, {rejected} contenaient un chiffre inventé et ont été bloqués.")