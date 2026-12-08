"""Extend the qualified per-head 2K selector to short AIME prompts."""

def bind(draft):
    selection = draft.Selection
    budget = draft.BUDGET
    assert budget == 2048 and draft.POLICY == "F"

    class AimeSelection(selection):
        def prefill(self, backend, original, args, kwargs):
            result = super().prefill(backend, original, args, kwargs)
            prefix, count, total = draft.span(args[4])
            if prefix + count == total and total <= budget:
                self.next_refresh = budget + 1
            return result

        def rank(self, history, locations, *, prefill):
            if prefill or self.event_number:
                return super().rank(history, locations, prefill=prefill)
            # When a short prompt enters the budget during generation, the
            # initial selection uses committed draft queries, just like prefill.
            # Schedule the next refresh relative to this actual committed prefix.
            guide = self.guide
            self.guide = None
            self.next_refresh = history
            try:
                super().rank(history, locations, prefill=False)
            finally:
                self.guide = guide
            self.did_refresh = False

    draft.Selection = AimeSelection
