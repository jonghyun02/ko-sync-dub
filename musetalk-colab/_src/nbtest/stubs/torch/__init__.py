"""Test stub: only what make_tts.py touches."""


class _Cuda:
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def manual_seed_all(seed):
        pass


cuda = _Cuda()


def manual_seed(seed):
    pass
