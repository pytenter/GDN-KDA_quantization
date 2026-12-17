"""Round feedback for the adapted Hibana acceptance-depth baseline."""


class HibanaFeedback:
    def __init__(self):
        self.accepted=0.8
        self.tested=1.0

    @property
    def q(self):
        return min(self.accepted/self.tested,0.999)

    def observe(self,depth,accepted):
        assert 0<=accepted<=depth
        self.accepted=0.9*self.accepted+0.1*accepted
        self.tested=0.9*self.tested+0.1*(accepted+(accepted<depth))
