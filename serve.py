# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Entry point named in submission.yaml: serves the DJO² agent loop from harness.py on $PORT."""
import harness
import taskbridge

if __name__ == "__main__":
  taskbridge.run(harness.solve)
