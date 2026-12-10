"""MQTT: receive commands, publish replies and status.

Uses the class broker over WebSockets (ws://test.mosquitto.org:8080), as the
assignment specifies. If WebSockets can't connect for a while, it switches
to plain TCP (port 1883) on the same broker, since a demo that's offline
because of a transport detail is worse.

paho runs its network loop on its own thread; incoming commands go into a
queue that the main loop reads.
"""

import json
import queue
import random
import threading
import time

import paho.mqtt.client as mqtt

import config


class MqttLink:
    def __init__(self, log=print, host=None, ws_port=None, tcp_port=None, inbox=None):
        self.log = log
        self.host = host or config.BROKER_HOST
        self.ws_port = ws_port or config.BROKER_WS_PORT
        self.tcp_port = tcp_port or config.BROKER_TCP_PORT
        self.inbox = inbox if inbox is not None else queue.Queue()
        self.connected = threading.Event()
        self.transport = "websockets"
        self.client = None
        self._started = 0.0
        self._connect()

    def _make_client(self):
        cid = f"{config.OWNER}-{config.DOG_NAME.lower()}-{random.randint(0, 99999)}"
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid,
                        transport=self.transport)
        if self.transport == "websockets":
            c.ws_set_options(path="/mqtt")
        # if we drop off, the broker tells everyone we're offline
        c.will_set(config.STATUS_TOPIC, json.dumps({"online": False, "dog": config.DOG_NAME}),
                   qos=1, retain=True)
        c.reconnect_delay_set(min_delay=1, max_delay=15)
        c.on_connect = self._on_connect
        c.on_disconnect = self._on_disconnect
        c.on_message = self._on_message
        return c

    def _connect(self):
        if self.client is not None:
            try:
                self.client.loop_stop()
                self.client.disconnect()
            except Exception:
                pass
        self.client = self._make_client()
        port = self.ws_port if self.transport == "websockets" else self.tcp_port
        self.log(f"MQTT: connecting to {self.host}:{port} ({self.transport})")
        self._started = time.time()
        self.client.connect_async(self.host, port, keepalive=30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            self.log(f"MQTT: connect refused: {reason_code}")
            return
        self.connected.set()
        client.subscribe(config.CMD_TOPIC, qos=1)
        client.subscribe(config.STATUS_TOPIC, qos=1)   # status requests
        self.log(f"MQTT: connected to {self.host} ({self.transport}), listening on {config.CMD_TOPIC}")

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected.clear()
        self.log(f"MQTT: {self.host} disconnected ({reason_code}), reconnecting")

    def _on_message(self, client, userdata, msg):
        try:
            text = msg.payload.decode("utf-8", errors="replace")
        except Exception:
            return
        self.inbox.put((msg.topic, text, time.time()))

    def tick(self):
        """Called from the main loop: fall back to TCP if WebSockets never connects."""
        if (not self.connected.is_set() and self.transport == "websockets"
                and time.time() - self._started > 20):
            self.log(f"MQTT: {self.host} WebSockets didn't connect in 20 s, trying TCP")
            self.transport = "tcp"
            self._connect()

    def get(self):
        try:
            return self.inbox.get_nowait()
        except queue.Empty:
            return None

    def publish(self, topic, text, retain=False):
        if not isinstance(text, str):
            text = json.dumps(text)
        self.client.publish(topic, text, qos=1, retain=retain)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


class MultiLink:
    """The class broker plus backup brokers, all with the same topics.
    Commands from any of them go into one inbox; replies go out on all."""

    def __init__(self, log=print):
        self.inbox = queue.Queue()
        self.links = [MqttLink(log=log, inbox=self.inbox)]
        for host, ws, tcp in getattr(config, "BACKUP_BROKERS", []):
            self.links.append(MqttLink(log=log, host=host, ws_port=ws, tcp_port=tcp, inbox=self.inbox))
        self._recent = {}     # (topic, text) -> time: drop a command seen on two brokers

    @property
    def transport(self):
        return " + ".join(f"{l.host.split('.')[-2]}:{l.transport if l.connected.is_set() else 'down'}"
                          for l in self.links)

    def tick(self):
        for l in self.links:
            l.tick()

    def get(self):
        while True:
            try:
                topic, text, t = self.inbox.get_nowait()
            except queue.Empty:
                return None
            key = (topic, text)
            if t - self._recent.get(key, -1e9) < 3.0 and not text.lstrip().startswith("{"):
                continue      # the same command arrived on another broker
            self._recent[key] = t
            if len(self._recent) > 200:
                self._recent = {k: v for k, v in self._recent.items() if t - v < 10}
            return topic, text, t

    def publish(self, topic, text, retain=False):
        for l in self.links:
            try:
                l.publish(topic, text, retain=retain)
            except Exception:
                pass

    def close(self):
        for l in self.links:
            l.close()
