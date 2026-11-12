"""Entry point: ``python -m app.worker --input IN --output OUT``."""

from app.worker.pipeline import main

raise SystemExit(main())
