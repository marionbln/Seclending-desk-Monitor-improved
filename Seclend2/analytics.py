import pandas as pd

# Constante : un titre est "special" si son fee de marché est d'au moins 100 bps
SPECIAL_THRESHOLD_BPS = 100.0

# Définit une fonction qui reçoit l'inventaire et les prêts
def position_view(inventory, loans):
    # Table de correspondance isin -> prix :
    #   set_index("isin") : les isin deviennent les étiquettes des lignes
    #   ["price"]          : on ne garde que la colonne prix
    price = inventory.set_index("isin")["price"]

        # assign : ajoute des colonnes au tableau des prêts ; le résultat s'appelle lent
    lent = loans.assign(
        # Nouvelle colonne notional = quantité × prix du titre
        #   .map(price) : remplace chaque isin par son prix (comme une RECHERCHEV)
        notional=loans["qty"] * loans["isin"].map(price),
        # Nouvelle colonne daily_fee = valeur × fee / 10 000 (bps -> taux) / 360 (an -> jour)
        #   lambda d : mini-fonction qui reçoit le tableau, pour utiliser notional créée juste au-dessus
        daily_fee=lambda d: d["notional"] * d["fee_bps"] / 1e4 / 360,
    )


    # groupby("isin") : regroupe les prêts d'un même titre
    # agg(...)        : pour chaque groupe, calcule :
    agg = lent.groupby("isin").agg(
        on_loan_qty=("qty", "sum"),              # somme des quantités
        on_loan_notional=("notional", "sum"),    # somme des valeurs prêtées
        daily_fee=("daily_fee", "sum"),          # somme des revenus du jour
        n_loans=("loan_id", "count"),            # nombre de prêts
    )
    # join(agg)  : colle ces totaux à l'inventaire en faisant correspondre les isin
    # fillna(0)  : met 0 dans les cases vides (titres jamais prêtés)
    view = inventory.set_index("isin").join(agg).fillna(0)

    # Nouvelle colonne : part du stock qui est prêtée (calcul ligne par ligne)
    view["utilisation"] = view["on_loan_qty"] / view["lendable_qty"] #preté sur pretable

    # Nouvelle colonne Vrai/Faux : le titre est-il un special ?
    view["is_special"] = view["market_fee_bps"] >= SPECIAL_THRESHOLD_BPS

    # reset_index : l'isin redevient une colonne normale, lignes renumérotées 0, 1, 2...
    # return      : la fonction renvoie ce tableau
    return view.reset_index()



    # Définit une fonction qui reçoit le tableau par titre (view)
def desk_summary(view):
    """Les grands chiffres du jour, dans un dictionnaire."""

    # Valeur totale prêtable : stock × prix sur chaque ligne, puis somme de toutes les lignes
    lendable_value = (view["lendable_qty"] * view["price"]).sum()

    # Renvoie un dictionnaire {étiquette: valeur}
    return {
        # len : nombre de lignes = nombre de titres (60)
        "securities": len(view),
        # Somme de la colonne : valeur totale prêtée
        "on_loan_notional": view["on_loan_notional"].sum(),
        # Prêté / prêtable : utilisation en valeur
        "utilisation_value": view["on_loan_notional"].sum() / lendable_value,
        # Somme des revenus : revenu total du jour
        "daily_fee_revenue": view["daily_fee"].sum(),
        # Somme de Vrai/Faux (Vrai = 1) : nombre de specials ; int() -> nombre entier
        "specials": int(view["is_special"].sum()),
        # loc[lignes, colonne] : garde les lignes où is_special est Vrai, colonne daily_fee
        # -> revenu des specials, divisé par le revenu total
        "specials_revenue_share": view.loc[view["is_special"], "daily_fee"].sum()
        / view["daily_fee"].sum(),
    }


# Ne s'exécute que si on lance ce fichier directement (python analytics.py)
if __name__ == "__main__":
    # Récupère les 2 fonctions du fichier data.py (même dossier)
    from data import make_inventory, make_loans

    # Crée l'inventaire
    inv = make_inventory()
    # Crée les prêts à partir de l'inventaire
    loans = make_loans(inv)
    # Calcule le tableau par titre
    view = position_view(inv, loans)
    # Affiche les 5 premières lignes
    print(view.head())
    # Affiche les grands chiffres
    print(desk_summary(view))