"""python -m audiolab [command ...]  (no command: open the app)"""

if __name__ == "__main__":
    import sys

    from audiolab.cli import main

    sys.exit(main())
