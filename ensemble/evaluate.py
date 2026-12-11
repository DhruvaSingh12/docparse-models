"""Command-line entry point for validation sweeps and final split evaluation."""

try:
    from .benchmark import main
except ImportError:
    from benchmark import main


if __name__ == "__main__":
    main()
