#!/bin/bash
# Boot script for a job VM: power the machine off when its job stops reporting.
# A job touches /var/run/galaxy/heartbeat while it is alive. No heartbeat for
# IDLE_MINUTES (instance metadata "idle-minutes", default 20), or a
# /var/run/galaxy/done file, powers the VM off.
mkdir -p /var/run/galaxy
chmod 777 /var/run/galaxy
touch /var/run/galaxy/heartbeat
chmod 666 /var/run/galaxy/heartbeat
IDLE_MINUTES=$(curl -sf -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/idle-minutes || echo 20)
cat > /usr/local/bin/galaxy-watchdog.sh <<WD
#!/bin/bash
while sleep 60; do
  now=\$(date +%s)
  beat=\$(stat -c %Y /var/run/galaxy/heartbeat 2>/dev/null || echo 0)
  if [ -e /var/run/galaxy/done ] || [ \$(( now - beat )) -gt \$(( ${IDLE_MINUTES} * 60 )) ]; then
    shutdown -h now
  fi
done
WD
chmod +x /usr/local/bin/galaxy-watchdog.sh
systemctl stop galaxy-watchdog 2>/dev/null
systemd-run --unit galaxy-watchdog --description "power off when the job goes quiet" /usr/local/bin/galaxy-watchdog.sh
