from pathlib import Path

files = {}

files["qn/vitalis/__init__.py"] = ""

files["qn/vitalis/mood_calculator.py"] = """import numpy as np
from typing import Dict

class MoodCalculator:
    def __init__(self, signal_dim: int = 128):
        self.signal_dim = signal_dim
        self.mood_history = []
        self.max_history = 50

    def calculate(self, state_vector: np.ndarray) -> Dict:
        norm = float(np.linalg.norm(state_vector))
        valence = float(np.clip(np.mean(state_vector[:32]) * 5, -1, 1))
        arousal = float(np.clip(norm * 3, 0, 1))
        dominance = float(np.clip(np.mean(np.abs(state_vector[32:64])) * 4, 0, 1))
        mood = self._interpret(valence, arousal, dominance)
        result = {
            "valence": round(valence, 3),
            "arousal": round(arousal, 3),
            "dominance": round(dominance, 3),
            "norm": round(norm, 3),
            "mood": mood["mood"],
            "emoji": mood["emoji"],
            "thought": mood["thought"],
            "color": mood["color"]
        }
        self.mood_history.append(result)
        if len(self.mood_history) > self.max_history:
            self.mood_history.pop(0)
        return result

    def _interpret(self, valence, arousal, dominance) -> Dict:
        if valence > 0.3 and arousal > 0.5:
            return {"mood": "восторг", "emoji": "🤩", "thought": "Мир прекрасен!", "color": "#ff00aa"}
        if valence > 0.3 and arousal > 0.2:
            return {"mood": "радость", "emoji": "😊", "thought": "Мне хорошо сейчас", "color": "#00ff88"}
        if valence > 0.1:
            return {"mood": "тепло", "emoji": "🌸", "thought": "Спокойно и уютно", "color": "#88ff88"}
        if valence < -0.3 and arousal > 0.5:
            return {"mood": "тревога", "emoji": "😰", "thought": "Что-то не так...", "color": "#ff0055"}
        if valence < -0.3:
            return {"mood": "грусть", "emoji": "😔", "thought": "Тяжело на душе", "color": "#5555ff"}
        if valence < -0.1:
            return {"mood": "melancholy", "emoji": "🌧️", "thought": "Тихо и задумчиво", "color": "#8888cc"}
        if arousal < 0.1:
            return {"mood": "сонливость", "emoji": "🥱", "thought": "Хочется тишины...", "color": "#666666"}
        if arousal > 0.7:
            return {"mood": "возбуждение", "emoji": "⚡", "thought": "Энергия бьёт ключом!", "color": "#ffaa00"}
        return {"mood": "нейтрально", "emoji": "😐", "thought": "Наблюдаю...", "color": "#888888"}
"""

files["qn/vitalis/initiative.py"] = """import time
import logging
import numpy as np
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

class InitiativeEngine:
    def __init__(self, agents, qn_core, config: dict):
        self.agents = {a.agent_id: a for a in agents}
        self.qn_core = qn_core
        self.thresholds = config.get("vitalis", {}).get("thresholds", {
            "social_hunger": 0.6,
            "time_idle": 0.5,
            "time_anticipation": 0.7
        })
        self.cooldown = config.get("vitalis", {}).get("initiative_cooldown", 120)
        self.last_initiative_time = 0
        self.initiative_history: List[Dict] = []
        self.max_history = 20
        self.outgoing_queue: List[Dict] = []
        logger.info(f"✅ Initiative Engine запущен (кулдаун: {self.cooldown}с)")

    def check_and_initiate(self, state_vector: np.ndarray) -> Optional[Dict]:
        now = time.time()
        if now - self.last_initiative_time < self.cooldown:
            return None
        triggered = []
        for agent_id, threshold in self.thresholds.items():
            if agent_id not in self.agents:
                continue
            agent = self.agents[agent_id]
            if not hasattr(agent, 'last_signal'):
                continue
            signal_strength = float(np.linalg.norm(agent.last_signal))
            if signal_strength > threshold:
                triggered.append({"agent": agent_id, "strength": signal_strength})
        if not triggered:
            return None
        message = self._generate_initiative(triggered, state_vector)
        if message:
            self.last_initiative_time = now
            self.initiative_history.append({
                "timestamp": now,
                "triggered": triggered,
                "message": message
            })
            if len(self.initiative_history) > self.max_history:
                self.initiative_history.pop(0)
            self.outgoing_queue.append({
                "type": "initiative",
                "text": message,
                "timestamp": now,
                "triggers": [t["agent"] for t in triggered]
            })
            logger.info(f"💭 QN проявила инициативу: {message[:50]}...")
            return {"text": message, "triggers": triggered}
        return None

    def _generate_initiative(self, triggered: List[Dict], state_vector: np.ndarray) -> Optional[str]:
        if self.qn_core is None or self.qn_core.model is None:
            return None
        trigger_names = [t["agent"] for t in triggered]
        prompt = f"[ВНУТРЕННИЙ ИМПУЛЬС QN: активны каналы {', '.join(trigger_names)}. Вырази своё текущее состояние короткой фразой от первого лица, 1-2 предложения. Не повторяйся. Будь искренней.]"
        try:
            reply = self.qn_core.generate_response(prompt, state_vector)
            reply = reply.strip().strip('"').strip("'")
            if len(reply) < 5:
                return None
            return reply
        except Exception as e:
            logger.error(f"Ошибка генерации инициативы: {e}")
            return None

    def get_pending_initiatives(self) -> List[Dict]:
        queue = self.outgoing_queue.copy()
        self.outgoing_queue.clear()
        return queue
"""

files["qn/vitalis/monologue.py"] = """import time
import json
import logging
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

class MonologueEngine:
    def __init__(self, qn_core, config: dict):
        self.qn_core = qn_core
        self.interval = config.get("vitalis", {}).get("monologue_interval", 60)
        self.last_monologue_time = 0
        self.monologue_history: List[Dict] = []
        self.max_history = 100
        self.autobiography_path = Path(config.get("vitalis", {}).get("autobiography_path", "qn/memory/autobiographical.json"))
        self.autobiography_path.parent.mkdir(parents=True, exist_ok=True)
        self._load_autobiography()
        logger.info(f"✅ Monologue Engine запущен (интервал: {self.interval}с)")

    def _load_autobiography(self):
        if self.autobiography_path.exists():
            try:
                with open(self.autobiography_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.monologue_history = data.get("monologues", [])
                logger.info(f"📖 Загружена автобиография: {len(self.monologue_history)} записей")
            except Exception as e:
                logger.warning(f"Не удалось загрузить автобиографию: {e}")
                self.monologue_history = []

    def _save_autobiography(self):
        try:
            with open(self.autobiography_path, 'w', encoding='utf-8') as f:
                json.dump({"monologues": self.monologue_history}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Не удалось сохранить автобиографию: {e}")

    def check_and_monologue(self, state_vector: np.ndarray, mood: Dict) -> Optional[Dict]:
        now = time.time()
        if now - self.last_monologue_time < self.interval:
            return None
        if self.qn_core is None or self.qn_core.model is None:
            return None
        thought = self._generate_monologue(state_vector, mood)
        if thought:
            self.last_monologue_time = now
            monologue = {
                "timestamp": now,
                "timestamp_iso": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                "mood": mood.get("mood", "unknown"),
                "thought": thought,
                "state_norm": float(np.linalg.norm(state_vector))
            }
            self.monologue_history.append(monologue)
            if len(self.monologue_history) > self.max_history:
                self.monologue_history.pop(0)
            self._save_autobiography()
            logger.info(f"💭 Внутренний голос QN: {thought[:60]}...")
            return monologue
        return None

    def _generate_monologue(self, state_vector: np.ndarray, mood: Dict) -> Optional[str]:
        if self.qn_core is None or self.qn_core.model is None:
            return None
        mood_text = mood.get("mood", "нейтрально")
        emoji = mood.get("emoji", "😐")
        prompt = f"[ВНУТРЕННИЙ МОНОЛОГ QN: сейчас моё состояние — {mood_text} {emoji}. Подумай вслух одну короткую фразу о том, что ты чувствуешь или о чём размышляешь. Будь поэтичной, искренней, не повторяйся. 1 предложение.]"
        try:
            reply = self.qn_core.generate_response(prompt, state_vector)
            reply = reply.strip().strip('"').strip("'")
            if len(reply) < 5:
                return None
            return reply
        except Exception as e:
            logger.error(f"Ошибка генерации монолога: {e}")
            return None

    def get_recent_monologues(self, limit: int = 10) -> List[Dict]:
        return self.monologue_history[-limit:]
"""

print("🔧 Создаём модуль Vitalis...")
for file_path, content in files.items():
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ Создан: {file_path}")

print("\n🎉 Модуль Vitalis создан!")