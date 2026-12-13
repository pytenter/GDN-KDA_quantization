"""Run the frozen 10K/40K/80K study with the selected target verifier."""

import compare
import study


if __name__ in ("__main__", "__mp_main__"):
    study.configure()
    if __name__ == "__mp_main__":
        compare.install()
    else:
        raise SystemExit(compare.main())
