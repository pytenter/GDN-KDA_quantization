"""Rebind the existing 0H transactional verifier to its native-basis KDA codec."""
import os

def install():
    import spec_adapter as original
    if getattr(original, "rift_installed", False):
        return
    from mixed import ValueBasis
    def native_basis(_previous, _matrix):
        return ValueBasis("I")
    original.ValueBasis = native_basis
    original.install()
    from physical import install as physical
    physical(original)
    if os.environ.get("RIFT_TARGET_MATCH","1")=="1":
        from target_mla import install as target_match
        target_match()
    from draft import install as draft
    draft()
    original.rift_installed = True
