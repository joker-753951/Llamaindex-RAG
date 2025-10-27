class State:
    def __init__(self, v, X, cost):
        self.X = X
        self.v = v
        self.cost = cost

    def __lt__(self, other):
        return self.cost < other.cost

    def __le__(self, other):
        return self.cost <= other.cost

    def __gt__(self, other):
        return self.cost > other.cost

    def __ge__(self, other):
        return self.cost >= other.cost

if __name__ == "__main__":
    a = State(1,2,3)
    c = a.cost
    print(c)
