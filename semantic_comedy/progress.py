"""The shared progress display (rich), so a long step never looks frozen.
Use console.status("...") for work with no steps to count, and progress_bar() for loops."""
from rich.console import Console
from rich.progress import Progress, ProgressColumn, SpinnerColumn, TimeElapsedColumn

console = Console()


def progress_bar(*extra_columns: ProgressColumn, **kwargs) -> Progress:
    """Return a rich progress display: spinner, rich's default bar, any extra columns, and a running clock."""
    return Progress(SpinnerColumn(), *Progress.get_default_columns(), *extra_columns, TimeElapsedColumn(),
                    console=console, **kwargs)
