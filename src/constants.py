# Definizione dei 4 semi della tradizione italiana
SEMI = ['Danari', 'Coppe', 'Spade', 'Bastoni']

# Definizione dei valori delle carte
# Ogni valore ha: (Punti per il calcolo finale, Forza per vincere la mano)
# L'Asso è il più forte (12), il Due il più debole (3)
VALORI = {
    'Asso':   (11, 12),
    'Tre':    (10, 11),
    'Re':     (4, 10),
    'Cavallo':(3, 9),
    'Fante':  (2, 8),
    'Sette':  (0, 7),
    'Sei':    (0, 6),
    'Cinque': (0, 5),
    'Quattro':(0, 4),
    'Due':    (0, 3)
}

# Generiamo il mazzo completo di 40 carte come stringhe univoche
# Esempio: "Asso_Danari", "Tre_Spade", ecc.
MAZZO = [f"{v}_{s}" for v in VALORI.keys() for s in SEMI]

def evaluate_winner(card_first, card_second, seme_briscola):
    v1, s1 = card_first.split('_')
    v2, s2 = card_second.split('_')
    
    f1 = VALORI[v1][1]
    f2 = VALORI[v2][1]

    # Se la seconda è briscola e la prima no, vince SEMPRE la seconda
    if s2 == seme_briscola and s1 != seme_briscola:
        return 2
    # Se la prima è briscola e la seconda no, vince SEMPRE la prima
    if s1 == seme_briscola and s2 != seme_briscola:
        return 1
    # Se sono entrambi dello stesso seme (briscola o no)
    if s1 == s2:
        return 1 if f1 > f2 else 2
    
    # Se sono semi diversi e nessuna è briscola
    return 1