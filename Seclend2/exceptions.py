# Charge pandas (tableaux)
import pandas as pd
# Charge le modèle IsolationForest depuis scikit-learn (machine learning)
from sklearn.ensemble import IsolationForest

# Les 3 seuils des règles, en constantes (faciles à modifier)
MIN_COLLATERAL_PCT = 102.0      # garantie minimum : 102 %
FEE_DEVIATION_LIMIT = 0.30      # écart maximum au fee du marché : 30 %
MAX_DAYS_OPEN = 365             # ancienneté maximum : 1 an


# ---------- 1. LES RÈGLES ----------
def rule_exceptions(inventory, loans):
    # Table isin -> infos du titre
    inv = inventory.set_index("isin")

    # join : ajoute à chaque prêt le fee du marché et le stock de son titre
    #   on="isin" : fait correspondre la colonne isin des prêts avec les étiquettes de inv
    df = loans.join(inv[["market_fee_bps", "lendable_qty"]], on="isin")

    # Pour chaque prêt : total prêté sur son titre
    #   groupby("isin")["qty"] : les quantités, regroupées par titre
    #   transform("sum")       : fait la somme du groupe et la recopie sur chaque ligne
    lent_per_isin = df.groupby("isin")["qty"].transform("sum")

    # Dictionnaire {raison: colonne Vrai/Faux} ; Vrai = le prêt enfreint la règle
    checks = {
        # garantie sous 102 %
        "Collateral below 102%": df["collateral_pct"] < MIN_COLLATERAL_PCT,
        # écart relatif au marché : fee / fee_marché - 1 ; abs() enlève le signe ; > 30 %
        "Fee far from market": (df["fee_bps"] / df["market_fee_bps"] - 1).abs() > FEE_DEVIATION_LIMIT,
        # plus d'un an
        "Loan open > 1 year": df["days_open"] > MAX_DAYS_OPEN,
        # total prêté sur le titre supérieur au stock
        "Lent more than lendable": lent_per_isin > df["lendable_qty"],
    }

    # Liste vide où on range les résultats de chaque règle
    out = []
    # Boucle : pour chaque paire (raison, colonne Vrai/Faux) du dictionnaire
    for reason, mask in checks.items():
        # df.loc[mask, colonnes] : garde seulement les lignes à Vrai, et 3 colonnes
        # .assign(...)           : ajoute la raison et la source "rule"
        hits = df.loc[mask, ["loan_id", "isin", "counterparty"]].assign(reason=reason, source="rule")
        # append : ajoute ce petit tableau à la liste
        out.append(hits)
    # concat : empile tous les petits tableaux en un seul ; ignore_index renumérote 0, 1, 2...
    return pd.concat(out, ignore_index=True)


# ---------- 2. LE MODÈLE ----------
def anomaly_exceptions(inventory, loans, contamination=0.03, seed=0):
    # Ajoute à chaque prêt le fee du marché de son titre
    df = loans.join(inventory.set_index("isin")[["market_fee_bps"]], on="isin")

    # Les 3 informations que le modèle regarde pour chaque prêt
    features = pd.DataFrame({
        "fee_vs_market": df["fee_bps"] / df["market_fee_bps"],   # fee rapporté au marché (~1 si normal)
        "collateral_pct": df["collateral_pct"],                 # garantie
        "days_open": df["days_open"],                           # ancienneté
    })

    # Crée le modèle : ~3 % d'anomalies attendues ; seed fixée pour un résultat reproductible
    # .fit(features) : construit les 100 arbres sur ces données
    model = IsolationForest(contamination=contamination, random_state=seed).fit(features)

    # predict renvoie -1 (anomalie) ou 1 (normal) ; == -1 -> colonne Vrai/Faux
    flagged = model.predict(features) == -1

    # Garde les prêts signalés, avec leur raison et la source "model"
    return df.loc[flagged, ["loan_id", "isin", "counterparty"]].assign(
        reason="Unusual loan profile (anomaly model)", source="model"
    )


# ---------- 3. LA COMBINAISON ----------
def all_exceptions(inventory, loans):
    # Résultats des règles
    rules = rule_exceptions(inventory, loans)
    # Résultats du modèle
    model = anomaly_exceptions(inventory, loans)

    # Retire du modèle les prêts déjà trouvés par une règle
    #   model["loan_id"].isin(rules["loan_id"]) : Vrai si le prêt est déjà dans les règles
    #   ~ : "pas" (inverse Vrai et Faux)
    model = model[~model["loan_id"].isin(rules["loan_id"])]

    # Empile règles + modèle, puis trie par source puis par numéro de prêt
    return pd.concat([rules, model], ignore_index=True).sort_values(["source", "loan_id"])


# Test : ne s'exécute que si on lance ce fichier directement
if __name__ == "__main__":
    from data import make_inventory, make_loans

    inv = make_inventory()
    loans = make_loans(inv)
    # to_string(index=False) : affiche tout le tableau, sans les numéros de ligne
    print(all_exceptions(inv, loans).to_string(index=False))