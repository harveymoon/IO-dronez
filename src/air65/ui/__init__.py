"""The flight UI: `air65 ui` serves a local web dashboard (pre-flight checks, live flight, review).

The flight process (`air65 fly`) publishes its state over UDP on localhost and listens for
commands (go, abort, kill); the UI server is a separate process, so a slow or crashed UI can't
touch the 100 Hz control loop.
"""
