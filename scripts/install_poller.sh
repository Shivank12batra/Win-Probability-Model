#!/bin/sh
# Keep the once-a-minute job running on this Mac (starts at login, restarts if it stops).
#   scripts/install_poller.sh          install and start
#   scripts/install_poller.sh remove   stop and remove
set -eu
cd "$(dirname "$0")/.."
name=app.winchance.poller
plist="$HOME/Library/LaunchAgents/$name.plist"
launchctl bootout "gui/$(id -u)/$name" 2>/dev/null || true
[ "${1:-}" = remove ] && { rm -f "$plist"; echo removed; exit; }
mkdir -p logs "$HOME/Library/LaunchAgents"
cat > "$plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$name</string>
<key>ProgramArguments</key><array>
<string>/usr/bin/caffeinate</string><string>-i</string><string>$(command -v python3)</string><string>-m</string><string>wpm.live.poller</string><string>run</string>
</array>
<key>WorkingDirectory</key><string>$PWD</string>
<key>EnvironmentVariables</key><dict><key>PYTHONPATH</key><string>src</string></dict>
<key>RunAtLoad</key><true/><key>KeepAlive</key><true/><key>ThrottleInterval</key><integer>30</integer>
<key>StandardOutPath</key><string>$PWD/logs/poller.log</string>
<key>StandardErrorPath</key><string>$PWD/logs/poller.log</string>
</dict></plist>
P
launchctl bootstrap "gui/$(id -u)" "$plist"
echo "running; log: $PWD/logs/poller.log"
