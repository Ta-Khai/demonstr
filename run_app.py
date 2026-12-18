if __name__ == "__main__":
    # Record import/startup failures even in a windowed frozen build without stderr.
    import os
    from pathlib import Path
    import sys
    import traceback
    try:
        from app.main import main
        raise SystemExit(main())
    except Exception:
        root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BearingDiagnostics"
        if "--data-root" in sys.argv:
            root = Path(sys.argv[sys.argv.index("--data-root")+1])
        try:
            (root/"logs").mkdir(parents=True, exist_ok=True)
            (root/"logs/startup-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            raise SystemExit(1)
