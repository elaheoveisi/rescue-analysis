import sys
from contextlib import contextmanager


class SkipWith(Exception):
    pass


@contextmanager
def skip_run(flag, f):
    """Run or skip a pipeline block based on a single-word config flag.

    Use as ``with skip_run("skip", "step_name") as check, check():``. When flag
    is one of deactivated the inner check() raises SkipWith, which is swallowed
    here so the block body never runs; anything else runs it and prints a banner.

    Parameters
    ----------
    flag : str
        "skip" to skip the block, anything else to run it.
    f : str
        Block name shown in the banner.

    Yields
    ------
    callable
        The check() context manager to enter alongside skip_run.
    """

    @contextmanager
    def check_active():
        deactivated = ["skip"]
        p = ColorPrint()  # printing options
        if flag in deactivated:
            p.print_skip("{:>12}  {:>2}  {:>12}".format("Skipping the block", "|", f))
            raise SkipWith()
        else:
            p.print_run("{:>12}  {:>3}  {:>12}".format("Running the block", "|", f))
            yield

    try:
        yield check_active
    except SkipWith:
        pass


class ColorPrint:
    """ANSI-colored pipeline banners; skip and warning lines go to stderr."""

    @staticmethod
    def print_skip(message, end="\n"):
        sys.stderr.write("\x1b[88m" + message.strip() + "\x1b[0m" + end)

    @staticmethod
    def print_run(message, end="\n"):
        sys.stdout.write("\x1b[1;32m" + message.strip() + "\x1b[0m" + end)

    @staticmethod
    def print_warn(message, end="\n"):
        sys.stderr.write("\x1b[1;33m" + message.strip() + "\x1b[0m" + end)
