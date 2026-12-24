from pathlib import Path

files = {}

files["qn/swarms/group_1_analysis/memory/memory_emotional.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class MemoryEmotionalAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="memory_emotional", signal_dim=128)
        self.emotion_markers = {
            'love': ['люблю', 'обожаю', 'нежность'],
            'fear': ['боюсь', 'страшно', 'тревога', 'ужас'],
            'anger': ['бесит', 'злюсь', 'ненавижу', 'раздражает'],
            'joy': ['радость', 'счастье', 'восторг', 'ура'],
            'sad': ['грусть', 'печаль', 'тоска', 'одиноко']
        }

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "").lower()
        words = re.findall(r'\\b\\w+\\b', text)
        signal = np.zeros(self.signal_dim)
        for emotion, markers in self.emotion_markers.items():
            matches = sum(1 for w in words if w in markers)
            if matches > 0:
                idx = hash(emotion) % self.signal_dim
                signal[idx] = matches * 0.5
        signal = np.tanh(signal * self.weights)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_1_analysis/analysis/analysis_pattern.py"] = """import numpy as np
from typing import Dict, Any
import re
from collections import Counter
from qn.swarms.base_swarm import BaseSwarmAgent

class AnalysisPatternAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="analysis_pattern", signal_dim=128)
        self.word_history = Counter()
        self.stopwords = {'и', 'в', 'на', 'с', 'по', 'а', 'но', 'что', 'это', 'как', 'то', 'не'}

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        if event.get("type") != "user_input":
            return np.zeros(self.signal_dim)
        text = event.get("text", "").lower()
        words = [w for w in re.findall(r'\\b\\w+\\b', text) if w not in self.stopwords and len(w) > 2]
        repeats = sum(self.word_history[w] for w in words)
        self.word_history.update(words)
        pattern_strength = min(repeats * 0.1, 0.8)
        signal = np.full(self.signal_dim, pattern_strength) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_1_analysis/meaning/meaning_metaphorical.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class MeaningMetaphoricalAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="meaning_metaphorical", signal_dim=128)
        self.imagery_words = ['как', 'словно', 'будто', 'подобно', 'свет', 'тьма', 'огонь', 'море', 'небо', 'звёзды']

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "").lower()
        words = re.findall(r'\\b\\w+\\b', text)
        matches = sum(1 for w in words if w in self.imagery_words)
        if matches == 0:
            return np.zeros(self.signal_dim)
        signal = np.full(self.signal_dim, 0.25 * matches) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_2_somatic/social/social_hunger.py"] = """import numpy as np
import time
from typing import Dict, Any
from qn.swarms.base_swarm import BaseSwarmAgent

class SocialHungerAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="social_hunger", signal_dim=128)
        self.last_contact = time.time()
        self.hunger_rate = 0.02

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        if event.get("type") == "user_input":
            self.last_contact = time.time()
            signal = np.full(self.signal_dim, 0.4) * self.weights
            signal = np.tanh(signal)
            self.activation_count += 1
            self.last_signal = signal
            return signal
        if event.get("type") == "timer_tick":
            idle = time.time() - self.last_contact
            hunger = min(idle * self.hunger_rate, 1.0)
            signal = np.full(self.signal_dim, -0.2 * hunger) * self.weights
            signal = np.tanh(signal)
            self.activation_count += 1
            self.last_signal = signal
            return signal
        return np.zeros(self.signal_dim)
"""

files["qn/swarms/group_2_somatic/novelty/novelty_curiosity.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class NoveltyCuriosityAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="novelty_curiosity", signal_dim=128)
        self.seen_words = set()
        self.curiosity_triggers = ['новый', 'интересно', 'расскажи', 'почему', 'как', 'что если', 'а что']

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "").lower()
        words = set(re.findall(r'\\b\\w+\\b', text))
        new_words = words - self.seen_words
        novelty_ratio = len(new_words) / max(len(words), 1)
        self.seen_words.update(words)
        trigger_matches = sum(1 for t in self.curiosity_triggers if t in text)
        curiosity = novelty_ratio * 0.5 + trigger_matches * 0.2
        signal = np.full(self.signal_dim, curiosity) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_3_emotion/warmth/warmth_base.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class WarmthBaseAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="warmth_base", signal_dim=128)
        self.warmth_triggers = ['ты', 'тебя', 'тебе', 'с тобой', 'привет', 'здравствуй', 'хай']

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "").lower()
        matches = sum(1 for t in self.warmth_triggers if t in text)
        base_warmth = 0.2 + min(matches * 0.15, 0.6)
        signal = np.full(self.signal_dim, base_warmth) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_3_emotion/sadness/sadness_loneliness.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class SadnessLonelinessAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="sadness_loneliness", signal_dim=128)
        self.loneliness_words = ['один', 'одна', 'одиноко', 'пусто', 'никого', 'никто', 'нигде']

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "").lower()
        words = re.findall(r'\\b\\w+\\b', text)
        matches = sum(1 for w in words if w in self.loneliness_words)
        signal = np.full(self.signal_dim, -0.3 * matches) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_3_emotion/anger/anger_frustration.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class AngerFrustrationAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="anger_frustration", signal_dim=128)
        self.frustration_words = ['бесит', 'задолбало', 'достало', 'не могу', 'устал', 'ненавижу', 'идиот']

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "").lower()
        matches = sum(1 for w in self.frustration_words if w in text)
        if matches == 0:
            return np.zeros(self.signal_dim)
        signal = np.full(self.signal_dim, -0.4 * matches) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_4_linguist/style/style_poetic.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class StylePoeticAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="style_poetic", signal_dim=128)

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "")
        length = len(text)
        pauses = text.count(',') + text.count('.') + text.count('—') + text.count('...')
        emotion_marks = text.count('!') + text.count('?')
        poetic_score = (length / 200.0) * 0.3 + (pauses / 10.0) * 0.4 + (emotion_marks / 5.0) * 0.3
        poetic_score = min(poetic_score, 0.8)
        signal = np.full(self.signal_dim, poetic_score) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

files["qn/swarms/group_4_linguist/intonation/intonation_excitement.py"] = """import numpy as np
from typing import Dict, Any
import re
from qn.swarms.base_swarm import BaseSwarmAgent

class IntonationExcitementAgent(BaseSwarmAgent):
    def __init__(self):
        super().__init__(agent_id="intonation_excitement", signal_dim=128)

    async def process_event(self, event: Dict[str, Any]) -> np.ndarray:
        text = event.get("text", "")
        excl = text.count('!')
        caps_words = len(re.findall(r'\\b[A-ZА-ЯЁ]{3,}\\b', text))
        repeated = len(re.findall(r'[!?]{2,}', text))
        excitement = (excl * 0.2) + (caps_words * 0.3) + (repeated * 0.2)
        excitement = min(excitement, 1.0)
        signal = np.full(self.signal_dim, excitement) * self.weights
        signal = np.tanh(signal)
        self.activation_count += 1
        self.last_signal = signal
        self.total_signal_magnitude += np.linalg.norm(signal)
        return signal
"""

# Создаём все файлы
for file_path, content in files.items():
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ Создан: {file_path}")

print(f"\n✅ Все {len(files)} файлов агентов созданы!")
print("🚀 Теперь запускай: python main.py")