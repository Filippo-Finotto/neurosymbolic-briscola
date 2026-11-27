import random
from src.constants import MAZZO, VALORI, evaluate_winner

class BriscolaGame:
    def __init__(self):
        self.deck = list(MAZZO)
        random.shuffle(self.deck)
        self.briscola_card = self.deck[-1]
        self.seme_briscola = self.briscola_card.split('_')[1]
        
        self.player_hand = [self.deck.pop(0) for _ in range(3)]
        self.opponent_hand = [self.deck.pop(0) for _ in range(3)]
        
        self.player_points = 0
        self.opponent_points = 0

    def get_card_points(self, card):
        return VALORI[card.split('_')[0]][0]

    def evaluate_turn(self, c1, c2):
        return evaluate_winner(c1, c2, self.seme_briscola)