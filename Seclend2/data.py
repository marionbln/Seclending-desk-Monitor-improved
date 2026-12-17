import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
#sinon je ne vois pas toutes les colonnes du tableau quand je fais print(loans.head())
SECTORS = ["Financials", "Industrials", "Health Care", "Tech", "Consumer", "Energy"] #en maj car cst

def make_inventory(n=60, seed=0): #62 titres
        rng = np.random.default_rng(seed) #generateur de hasard. Avec la même seed, il donne toujours les mêmes tirages
        isins = [f"CH{rng.integers(10**9, 10**10)}" for _ in range(n)] # genere 60 nbr CH collé à un nombre aléatoire de 10 chiffres
        price = rng.lognormal(4.0, 0.6, n).round(2) # lognormal génère des nombres aléatoires selon une loi lognormale. 4.0 est la moyenne et 0.6 l'écart type. round(2) arrondi à 2 décimales. j'ai choisi la loi lognormale car elle est souvent utilisée pour modéliser les prix des actifs financiers. et jai choisi 4.0 et 0.6 car ils donnent des prix réalistes pour les titres financiers. ex : 4.0 et 0.6 donnent des prix entre 10 et 1000 CHF, ce qui est réaliste pour les titres financiers.
        lendable = rng.integers(20_000, 500_000, n) #60 nombres entiers entre 20 000 et 500 000 : la quantité prêtable de chaque titre. Les _ dans les nombres servent seulement à la lisibilité.
        special = rng.random(n) < 0.15 # ca donne un tableau de 60 booléens, avec une probabilité de 15% d'être True. Cela signifie que 15% des titres sont spéciaux.
        fee = np.where(special, rng.uniform(150, 900, n), rng.uniform(15, 60, n)) # si le titre est spécial, on lui attribue un frais entre 150 et 900 CHF, sinon entre 15 et 60 CHF. rng.uniform génère des nombres aléatoires selon une loi uniforme. fee est un tableau parce que np.where renvoie un tableau parce que special est un tableau. 
        
        return pd.DataFrame({
        "isin": isins,
        "sector": rng.choice(SECTORS, n), #choisit aléatoirement un secteur parmi les secteurs définis dans SECTORS pour chaque titre. rng.choice prend en entrée un tableau (SECTORS) et renvoie un tableau de n éléments choisis aléatoirement dans ce tableau.
        "price": price,
        "lendable_qty": lendable,
        "market_fee_bps": fee.round(1),
    }) # ca retourne un dataframe (dataframe = tableau à 2 dimensions avec des colonnes et des lignes) avec les colonnes isin, sector, price, lendable_qty et market_fee_bps. Chaque colonne est un tableau de 60 éléments. et lignes sont les titres. Chaque ligne correspond à un titre. Chaque colonne correspond à une caractéristique du titre.


####################################################################

COUNTERPARTIES = ["CPTY_A", "CPTY_B", "CPTY_C", "CPTY_D", "CPTY_E"]

def make_loans(inv, n=150, seed=1):
    rng = np.random.default_rng(seed) #La fonction prend l'inventaire et crée 150 prêts. On utilise une autre seed, sinon on aurait le même hasard que pour l'inventaire.
    rows = inv.sample(n, replace=True, random_state=seed).reset_index(drop=True) # sample = fct qui tire des lignes au hasard dans un dataframe. replace=True signifie qu'on peut tirer plusieurs fois la même ligne. random_state=seed permet de reproduire les mêmes tirages à chaque exécution. reset_index(drop=True) réinitialise l'index du dataframe pour qu'il commence à 0 et supprime l'ancienne colonne d'index.
    loans = pd.DataFrame({
        "loan_id": [f"L{i:04d}" for i in range(n)], #i va de 0 à 149. :04d écrit le nombre sur 4 chiffres, complété de zéros : L0000, L0001… L0149
        "isin": rows["isin"], #Chaque prêt reprend le code de son titre
        "counterparty": rng.choice(COUNTERPARTIES, n), #Chaque prêt est attribué à un contrepartie choisie aléatoirement parmi les 5 contreparties définies dans COUNTERPARTIES.
                "qty": (rows["lendable_qty"] * rng.uniform(0.02, 0.12, n)).astype(int), #La quantité prêtée est calculée en multipliant la quantité prêtable du titre par un facteur aléatoire compris entre 2% et 12%. rng.uniform génère des nombres aléatoires selon une loi uniforme. astype(int) convertit les nombres en entiers.
                        "fee_bps": (rows["market_fee_bps"] * rng.normal(1.0, 0.05, n)).round(1), #La commission du prêt est calculée en multipliant la commission du marché du titre par un facteur aléatoire suivant une loi normale centrée sur 1 avec un écart type de 0.05. rng.normal génère des nombres aléatoires selon une loi normale. round(1) arrondi à 1 décimale.
                                "collateral_pct": rng.normal(105, 0.8, n).round(2), #La valeur du collatéral est calculée en générant un nombre aléatoire suivant une loi normale centrée sur 105 avec un écart type de 0.8. round(2) arrondi à 2 décimales.
                                        "days_open": rng.integers(1, 120, n), #
    })

    #erreurs artificielles pour tester les alertes

    loans.loc[3, "fee_bps"] = 5.0 #Dans le tableau loans, à la ligne 3, colonne fee_bps, mets 5.0
    loans.loc[7, "collateral_pct"] = 99.1
    loans.loc[11, "days_open"] = 400
    loans.loc[15, "qty"] = int(rows.loc[15, "lendable_qty"] * 1.4) 

    return loans


if __name__ == "__main__": #Exécute ce qui suit seulement si on lance ce fichier directement (python data.py)
    #On crée l'inventaire et on le range dans inv. Puis on crée les prêts à partir de inv, et on les range dans loans
    inv = make_inventory() 
    loans = make_loans(inv)

    print(inv.head())
    print(loans.head())
    print(loans.shape)                  # doit afficher (150, 7)
    print(loans.loc[[3, 7, 11, 15]])    # les 4 erreurs

    # vérifications automatiques : rien ne s'affiche si tout va bien
    assert len(inv) == 60 # nombre de titres dans l'inventaire
    assert len(loans) == 150 # nombre de prêts dans le tableau
    assert (inv["price"] > 0).all() # tous les prix sont positifs et inv["price"] prend la colonne des prix et .all() vérifie que tous les éléments sont vrais
    assert loans.loc[7, "collateral_pct"] < 102 # le pourcentage de garantie est inférieur à 102 et 7 est l'index de la ligne du prêt avec le problème
    assert loans.loc[11, "days_open"] > 365 # le nombre de jours d'ouverture est supérieur à 365 et 11 est l'index de la ligne du prêt avec le problème
    print("Tout est OK")