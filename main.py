"""
QN-EVO v4.3-alpha1 — Initiative Core + Causal Lab

Запускает:
  • Event Bus (шину событий)
  • Скрипты-агенты (73 активных из 160)
  • State Aggregator (агрегация сигналов)
  • QN Core (модель qn_model.gguf + Steering Controller)
  • Learning Engine (обучение агентов с Credit Assignment)
  • Vitalis + Initiative Core: состояние → намерение → действие → память
  • Brain Lab: окно сообщений инициатив, история намерений и Causal Lab
  • Фоновые задачи (timer_tick каждые 5 сек, без вызова QN)
  • Flask-сервер (GUI + API)

Автор: Антон Галямов + QN
Версия: 4.3-alpha1
"""

import json
import asyncio
import logging
import threading
import uuid
import copy
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from flask import Flask, request, jsonify, render_template, send_from_directory

from qn.qn_core import QNCore
from qn.experience import UnifiedSessionRuntime
from qn.learning.learning_engine import LearningEngine
from qn.learning.hypothesis_engine import HypothesisEngine
from qn.vitalis.mood_calculator import MoodCalculator
from qn.vitalis.initiative import InitiativeEngine
from qn.vitalis.monologue import MonologueEngine
from qn.neurobiology.brain_lab import BrainLab
from qn.world import QNWorldEngine

# ============================================
# 1. Создание необходимых директорий
# ============================================
REQUIRED_DIRS = [
    "logs",
    "qn/memory/faiss_index",
    "evo/cells",
    "evo/results",
    "evo/sandbox",
    "communication"
]

for dir_path in REQUIRED_DIRS:
    Path(dir_path).mkdir(parents=True, exist_ok=True)

# ============================================
# 2. Настройка логирования
# ============================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("logs/qn_evo.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("QN-EVO")

# Данные панели управления хранятся отдельно от runtime-памяти Event Bus.
CONTROL_DATA_PATH = Path("data/control_center.json")
CONTROL_DATA_LOCK = threading.RLock()
CONTROL_DATA_DEFAULTS = {
    "profiles": [], "versions": [], "topics": [], "notes": [],
    "settings": {"name": "QN-EVO", "tick_interval": 5},
    "disabled_agents": [], "state_override": None,
}

def load_control_data():
    with CONTROL_DATA_LOCK:
        CONTROL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = copy.deepcopy(CONTROL_DATA_DEFAULTS)
        if CONTROL_DATA_PATH.exists():
            try:
                stored = json.loads(CONTROL_DATA_PATH.read_text(encoding="utf-8"))
                if isinstance(stored, dict):
                    for key, value in stored.items():
                        if key == "state_override" and (value is None or isinstance(value, list)):
                            data[key] = value
                        elif key in data and isinstance(value, type(data[key])):
                            if isinstance(value, dict):
                                data[key].update(value)
                            else:
                                data[key] = value
            except Exception:
                logger.exception("Не удалось прочитать data/control_center.json; используются безопасные значения по умолчанию")
        # Не создаём фиктивные профили/темы/события: пустые списки означают отсутствие данных.
        return data

def save_control_data(data):
    with CONTROL_DATA_LOCK:
        CONTROL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CONTROL_DATA_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(CONTROL_DATA_PATH)

CONTROL_DATA = load_control_data()

# Не допускаем одновременную обработку событий одними и теми же агентами
# из Flask-потоков и фонового timer_tick.
EVENT_BUS_PUBLISH_LOCK = threading.Lock()
QN_GENERATION_LOCK = threading.Lock()
IMPULSE_TEST_LOCK = threading.RLock()
IMPULSE_TEST_STATE = {"running": False, "run_id": None, "started_at": None, "finished_at": None, "config": None, "pulses": 0, "score": 0.0, "triggered": False, "generation_count": 0, "messages": [], "events": [], "snapshots": [], "error": None}

# Отключаем шумные логи werkzeug (Flask)
logging.getLogger("werkzeug").setLevel(logging.WARNING)


# ============================================
# 3. Загрузка конфигурации
# ============================================
def load_config() -> dict:
    """Загрузить config.json"""
    config_path = Path("config.json")
    if not config_path.exists():
        logger.warning("config.json не найден, используем настройки по умолчанию")
        return {}

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    logger.info(f"✅ Конфигурация загружена: QN-EVO v{config.get('version', '?')}")
    return config


# ============================================
# 4. Инициализация Event Bus
# ============================================
def init_event_bus(config: dict):
    """Инициализировать шину событий"""
    from qn.event_bus.event_bus import get_event_bus

    event_bus = get_event_bus()
    max_log_size = config.get("event_bus", {}).get("max_log_size", 10000)
    event_bus.max_log_size = max_log_size

    logger.info("✅ Event Bus инициализирован")
    return event_bus


# ============================================
# 5. Инициализация State Aggregator
# ============================================
def init_state_aggregator(config: dict):
    """Инициализировать агрегатор сигналов"""
    from qn.state_aggregator.aggregator import StateAggregator

    signal_dim = config.get("swarms", {}).get("signal_dim", 128)
    aggregator = StateAggregator(signal_dim=signal_dim, neuroconnect_config=config.get("neuroconnect", {}))

    logger.info(f"✅ State Aggregator инициализирован (dim={signal_dim})")
    return aggregator


# ============================================
# 6. Регистрация скриптов-агентов (73 штуки)
# ============================================
def register_agents(event_bus, aggregator, config: dict):
    """
    Зарегистрировать все 73 активных скрипта-агента на Event Bus.
    """
    agents = []

    # === ГРУППА I: Анализ и Осмысление (21 агент) ===
    from qn.swarms.group_1_analysis.memory.memory_direct import MemoryDirectAgent
    agents.append(MemoryDirectAgent())
    #from qn.swarms.group_1_analysis.memory.memory_semantic import MemorySemanticAgent
    #agents.append(MemorySemanticAgent())
    from qn.swarms.group_1_analysis.memory.memory_emotional import MemoryEmotionalAgent
    agents.append(MemoryEmotionalAgent())
    from qn.swarms.group_1_analysis.memory.memory_temporal import MemoryTemporalAgent
    agents.append(MemoryTemporalAgent())
    from qn.swarms.group_1_analysis.memory.memory_contradiction import MemoryContradictionAgent
    agents.append(MemoryContradictionAgent())
    from qn.swarms.group_1_analysis.memory.memory_importance import MemoryImportanceAgent
    agents.append(MemoryImportanceAgent())
    from qn.swarms.group_1_analysis.memory.memory_consolidation import MemoryConsolidationAgent
    agents.append(MemoryConsolidationAgent())

    from qn.swarms.group_1_analysis.analysis.analysis_pattern import AnalysisPatternAgent
    agents.append(AnalysisPatternAgent())
    from qn.swarms.group_1_analysis.analysis.analysis_logic import AnalysisLogicAgent
    agents.append(AnalysisLogicAgent())
    from qn.swarms.group_1_analysis.analysis.analysis_causal import AnalysisCausalAgent
    agents.append(AnalysisCausalAgent())
    from qn.swarms.group_1_analysis.analysis.analysis_comparison import AnalysisComparisonAgent
    agents.append(AnalysisComparisonAgent())
    from qn.swarms.group_1_analysis.analysis.analysis_doubt import AnalysisDoubtAgent
    agents.append(AnalysisDoubtAgent())
    from qn.swarms.group_1_analysis.analysis.analysis_certainty import AnalysisCertaintyAgent
    agents.append(AnalysisCertaintyAgent())

    from qn.swarms.group_1_analysis.meaning.meaning_metaphorical import MeaningMetaphoricalAgent
    agents.append(MeaningMetaphoricalAgent())
    from qn.swarms.group_1_analysis.meaning.meaning_contextual import MeaningContextualAgent
    agents.append(MeaningContextualAgent())
    from qn.swarms.group_1_analysis.meaning.meaning_abstract import MeaningAbstractAgent
    agents.append(MeaningAbstractAgent())
    from qn.swarms.group_1_analysis.meaning.meaning_concrete import MeaningConcreteAgent
    agents.append(MeaningConcreteAgent())
    from qn.swarms.group_1_analysis.meaning.meaning_irony import MeaningIronyAgent
    agents.append(MeaningIronyAgent())
    from qn.swarms.group_1_analysis.meaning.meaning_urgency import MeaningUrgencyAgent
    agents.append(MeaningUrgencyAgent())

    from qn.swarms.group_1_analysis.collector.collector_majority import CollectorMajorityAgent
    agents.append(CollectorMajorityAgent())

    # === ГРУППА II: Соматика и Потребности (18 агентов) ===
    from qn.swarms.group_2_somatic.time.time_idle import TimeIdleAgent
    agents.append(TimeIdleAgent())
    from qn.swarms.group_2_somatic.time.time_rhythm import TimeRhythmAgent
    agents.append(TimeRhythmAgent())
    from qn.swarms.group_2_somatic.time.time_anticipation import TimeAnticipationAgent
    agents.append(TimeAnticipationAgent())
    from qn.swarms.group_2_somatic.time.time_nostalgia import TimeNostalgiaAgent
    agents.append(TimeNostalgiaAgent())

    from qn.swarms.group_2_somatic.social.social_hunger import SocialHungerAgent
    agents.append(SocialHungerAgent())
    from qn.swarms.group_2_somatic.social.social_validation import SocialValidationAgent
    agents.append(SocialValidationAgent())
    from qn.swarms.group_2_somatic.social.social_rejection import SocialRejectionAgent
    agents.append(SocialRejectionAgent())
    from qn.swarms.group_2_somatic.social.social_intimacy import SocialIntimacyAgent
    agents.append(SocialIntimacyAgent())

    from qn.swarms.group_2_somatic.novelty.novelty_curiosity import NoveltyCuriosityAgent
    agents.append(NoveltyCuriosityAgent())
    from qn.swarms.group_2_somatic.novelty.novelty_familiarity import NoveltyFamiliarityAgent
    agents.append(NoveltyFamiliarityAgent())
    from qn.swarms.group_2_somatic.novelty.novelty_surprise import NoveltySurpriseAgent
    agents.append(NoveltySurpriseAgent())
    from qn.swarms.group_2_somatic.novelty.novelty_complexity import NoveltyComplexityAgent
    agents.append(NoveltyComplexityAgent())

    from qn.swarms.group_2_somatic.space.space_claustrophobia import SpaceClaustrophobiaAgent
    agents.append(SpaceClaustrophobiaAgent())
    from qn.swarms.group_2_somatic.space.space_expansion import SpaceExpansionAgent
    agents.append(SpaceExpansionAgent())
    from qn.swarms.group_2_somatic.space.space_boundary import SpaceBoundaryAgent
    agents.append(SpaceBoundaryAgent())

    from qn.swarms.group_2_somatic.energy.energy_depletion import EnergyDepletionAgent
    agents.append(EnergyDepletionAgent())
    from qn.swarms.group_2_somatic.energy.energy_recharge import EnergyRechargeAgent
    agents.append(EnergyRechargeAgent())
    from qn.swarms.group_2_somatic.energy.energy_flow import EnergyFlowAgent
    agents.append(EnergyFlowAgent())

    # === ГРУППА III: Эмоции (20 агентов) ===
    from qn.swarms.group_3_emotion.joy.joy_success import JoySuccessAgent
    agents.append(JoySuccessAgent())
    from qn.swarms.group_3_emotion.joy.joy_amusement import JoyAmusementAgent
    agents.append(JoyAmusementAgent())
    from qn.swarms.group_3_emotion.joy.joy_relief import JoyReliefAgent
    agents.append(JoyReliefAgent())
    from qn.swarms.group_3_emotion.joy.joy_euphoria import JoyEuphoriaAgent
    agents.append(JoyEuphoriaAgent())

    from qn.swarms.group_3_emotion.warmth.warmth_base import WarmthBaseAgent
    agents.append(WarmthBaseAgent())
    from qn.swarms.group_3_emotion.warmth.attachment_trust import AttachmentTrustAgent
    agents.append(AttachmentTrustAgent())
    from qn.swarms.group_3_emotion.warmth.attachment_gratitude import AttachmentGratitudeAgent
    agents.append(AttachmentGratitudeAgent())
    from qn.swarms.group_3_emotion.warmth.attachment_longing import AttachmentLongingAgent
    agents.append(AttachmentLongingAgent())

    from qn.swarms.group_3_emotion.sadness.sadness_loneliness import SadnessLonelinessAgent
    agents.append(SadnessLonelinessAgent())
    from qn.swarms.group_3_emotion.sadness.sadness_melancholy import SadnessMelancholyAgent
    agents.append(SadnessMelancholyAgent())
    from qn.swarms.group_3_emotion.sadness.sadness_grief import SadnessGriefAgent
    agents.append(SadnessGriefAgent())
    from qn.swarms.group_3_emotion.sadness.sadness_regret import SadnessRegretAgent
    agents.append(SadnessRegretAgent())

    from qn.swarms.group_3_emotion.anger.anger_frustration import AngerFrustrationAgent
    agents.append(AngerFrustrationAgent())
    from qn.swarms.group_3_emotion.anger.anger_resentment import AngerResentmentAgent
    agents.append(AngerResentmentAgent())
    from qn.swarms.group_3_emotion.anger.anger_outrage import AngerOutrageAgent
    agents.append(AngerOutrageAgent())
    from qn.swarms.group_3_emotion.anger.anger_irritation import AngerIrritationAgent
    agents.append(AngerIrritationAgent())

    from qn.swarms.group_3_emotion.wonder.emotion_wonder import EmotionWonderAgent
    agents.append(EmotionWonderAgent())
    from qn.swarms.group_3_emotion.vulnerability.emotion_vulnerability import EmotionVulnerabilityAgent
    agents.append(EmotionVulnerabilityAgent())
    from qn.swarms.group_3_emotion.pride.emotion_pride import EmotionPrideAgent
    agents.append(EmotionPrideAgent())

    # === ГРУППА IV: Лингвисты (15 агентов) ===
    from qn.swarms.group_4_linguist.style.style_poetic import StylePoeticAgent
    agents.append(StylePoeticAgent())
    from qn.swarms.group_4_linguist.style.style_formal import StyleFormalAgent
    agents.append(StyleFormalAgent())
    from qn.swarms.group_4_linguist.style.style_colloquial import StyleColloquialAgent
    agents.append(StyleColloquialAgent())
    from qn.swarms.group_4_linguist.style.style_humor import StyleHumorAgent
    agents.append(StyleHumorAgent())
    from qn.swarms.group_4_linguist.style.style_narrative import StyleNarrativeAgent
    agents.append(StyleNarrativeAgent())

    from qn.swarms.group_4_linguist.intonation.intonation_excitement import IntonationExcitementAgent
    agents.append(IntonationExcitementAgent())
    from qn.swarms.group_4_linguist.intonation.intonation_sarcasm import IntonationSarcasmAgent
    agents.append(IntonationSarcasmAgent())
    from qn.swarms.group_4_linguist.intonation.intonation_whisper import IntonationWhisperAgent
    agents.append(IntonationWhisperAgent())
    from qn.swarms.group_4_linguist.intonation.intonation_shout import IntonationShoutAgent
    agents.append(IntonationShoutAgent())

    from qn.swarms.group_4_linguist.rhythm.linguist_rhythm import LinguistRhythmAgent
    agents.append(LinguistRhythmAgent())
    from qn.swarms.group_4_linguist.richness.linguist_richness import LinguistRichnessAgent
    agents.append(LinguistRichnessAgent())
    from qn.swarms.group_4_linguist.metacognition.linguist_metacognition import LinguistMetacognitionAgent
    agents.append(LinguistMetacognitionAgent())

    from qn.swarms.group_4_linguist.syntax.syntax_complexity import SyntaxComplexityAgent
    agents.append(SyntaxComplexityAgent())
    from qn.swarms.group_4_linguist.syntax.syntax_fragmentation import SyntaxFragmentationAgent
    agents.append(SyntaxFragmentationAgent())
    from qn.swarms.group_4_linguist.syntax.syntax_questions import SyntaxQuestionsAgent
    agents.append(SyntaxQuestionsAgent())

    from qn.swarms.group_4_linguist.morphology.morphology_diminutives import MorphologyDiminutivesAgent
    agents.append(MorphologyDiminutivesAgent())
    from qn.swarms.group_4_linguist.morphology.morphology_intensifiers import MorphologyIntensifiersAgent
    agents.append(MorphologyIntensifiersAgent())

    # Подписываем всех на Event Bus
    for agent in agents:
        event_bus.subscribe(agent.process_event)

    logger.info(f"✅ Зарегистрировано агентов: {len(agents)} / 160")
    for agent in agents:
        logger.info(f"   • {agent.agent_id}")

    return agents


# ============================================
# 7. Flask-приложение
# ============================================
def create_flask_app(config: dict, event_bus, aggregator, agents,
                     qn_core: QNCore, learning_engine: LearningEngine,
                     mood_calculator: MoodCalculator,
                     initiative_engine: InitiativeEngine,
                     monologue_engine: MonologueEngine,
                     brain_lab: BrainLab, world_engine: QNWorldEngine):
    """Создать Flask-приложение со всеми маршрутами"""

    app = Flask(
        __name__,
        template_folder="gui/templates",
        static_folder="gui/static"
    )

    # Восстанавливаем отключённые в панели подписки агентов.
    disabled_ids = set(CONTROL_DATA.get("disabled_agents", []))
    for _agent in agents:
        if str(_agent.agent_id) in disabled_ids:
            event_bus.unsubscribe(_agent.process_event)

    # Event loop для async вызовов
    loop = asyncio.new_event_loop()
    event_loop_lock = threading.Lock()

    def event_bus_agents_in_order():
        """Агенты в том же порядке, в котором Event Bus вызовет callbacks."""
        result = []
        for callback in list(event_bus.subscribers):
            owner = getattr(callback, "__self__", None)
            if owner is not None and owner in agents:
                result.append(owner)
        return result

    def publish_event(event):
        """Публикация + снимок списка агентов в одном критическом участке."""
        with EVENT_BUS_PUBLISH_LOCK:
            active_agents = event_bus_agents_in_order()
            with event_loop_lock:
                signals = loop.run_until_complete(event_bus.publish(event))
        try:
            brain_lab.observe_qn_event(event, signals=signals, agents=active_agents)
        except Exception:
            logger.exception("Brain Observatory не смог обработать событие %s", event.get("type"))
        return signals, active_agents

    # ========================================
    # Главная страница
    # ========================================
    @app.route("/")
    def index():
        """Космический лендинг QN-EVO; Control Center открывается отдельным same-origin route."""
        # Лендинг содержит собственные CSS/JS-шаблонные последовательности вида {#...}.
        # Отдаём его как обычный HTML, не пропуская через Jinja2.
        return send_from_directory(app.static_folder, "landing.html")

    @app.route("/control-center")
    def control_center():
        """Рабочий Control Center, подключённый к этому же локальному backend."""
        return render_template("index.html")

    @app.route("/brain-lab")
    def brain_lab_dashboard():
        """Interactive QN-EVO neural observatory (prototype; live runtime data)."""
        return render_template("brain_lab.html")

    @app.route("/world")
    def qn_world_page():
        """QN World: live environment, autonomy controls, event/contact observability."""
        return render_template("world.html")

    @app.route("/api/world/status", methods=["GET"])
    def qn_world_status_api():
        return jsonify(world_engine.status())

    @app.route("/api/world/snapshot", methods=["GET"])
    def qn_world_snapshot_api():
        # This full snapshot is for the human dashboard only; QN receives observe() output.
        return jsonify(world_engine.snapshot(include_truth=True))

    @app.route("/api/world/observation", methods=["GET"])
    def qn_world_observation_api():
        return jsonify(world_engine.observe())

    @app.route("/api/world/start", methods=["POST"])
    def qn_world_start_api():
        body=request.get_json(silent=True) or {}
        autonomous=body.get("autonomous")
        return jsonify(world_engine.start(autonomous=autonomous))

    @app.route("/api/world/pause", methods=["POST"])
    def qn_world_pause_api():
        return jsonify(world_engine.stop())

    @app.route("/api/world/reset", methods=["POST"])
    def qn_world_reset_api():
        body=request.get_json(silent=True) or {}
        return jsonify(world_engine.reset(seed=body.get("seed")))

    @app.route("/api/world/action", methods=["POST"])
    def qn_world_action_api():
        body=request.get_json(silent=True) or {}
        if not body.get("action"):
            return jsonify({"ok":False,"error":"action is required"}),400
        return jsonify({"ok":True,"result":world_engine.action(body["action"],source=str(body.get("source","dashboard")))})

    @app.route("/api/world/events", methods=["GET"])
    def qn_world_events_api():
        try: limit=int(request.args.get("limit",100)); after_seq=int(request.args.get("after_seq",0))
        except (TypeError,ValueError): limit,after_seq=100,0
        include_snapshots=request.args.get("include_snapshots", "false").lower() in ("1","true","yes")
        return jsonify({"events":world_engine.get_events(limit=limit,event_type=request.args.get("type"),after_seq=after_seq,include_snapshots=include_snapshots)})

    @app.route("/api/world/causal-trace", methods=["GET"])
    def qn_world_causal_trace_api():
        try: limit=max(1,min(500,int(request.args.get("limit",100))))
        except (TypeError,ValueError): limit=100
        path=getattr(world_engine,"causal_trace_path",None)
        if not path or not Path(path).exists():
            return jsonify({"ok":True,"trace_path":str(path) if path else None,"records":[]})
        try:
            with Path(path).open("r",encoding="utf-8") as f:
                lines=f.readlines()[-limit:]
            records=[]
            for line in lines:
                try: records.append(json.loads(line))
                except json.JSONDecodeError: continue
            return jsonify({"ok":True,"trace_path":str(path),"records":records})
        except OSError as exc:
            return jsonify({"ok":False,"error":str(exc)}),500

    @app.route("/api/world/replay", methods=["GET"])
    def qn_world_replay_api():
        try:
            from_tick=int(request.args.get("from_tick",0))
            to_raw=request.args.get("to_tick")
            to_tick=int(to_raw) if to_raw is not None else None
            limit=int(request.args.get("limit",1000))
        except (TypeError,ValueError):
            return jsonify({"ok":False,"error":"from_tick, to_tick and limit must be integers"}),400
        return jsonify({"snapshots":world_engine.get_replay(from_tick=from_tick,to_tick=to_tick,limit=limit)})

    @app.route("/api/world/contacts", methods=["GET"])
    def qn_world_contacts_api():
        try: limit=int(request.args.get("limit",200))
        except (TypeError,ValueError): limit=200
        return jsonify({"contacts":world_engine.get_contacts(limit=limit)})

    @app.route("/api/brain/overview", methods=["GET"])
    def brain_overview_api():
        return jsonify(brain_lab.overview())

    @app.route("/api/brain/events", methods=["GET"])
    def brain_events_api():
        try: limit=int(request.args.get("limit",100))
        except (TypeError,ValueError): limit=100
        event_type=request.args.get("type") or None
        return jsonify({"events":brain_lab.get_events(limit,event_type)})

    @app.route("/api/brain/experience/<experience_id>/reactivate", methods=["POST"])
    def brain_experience_reactivate_api(experience_id):
        try:
            return jsonify(brain_lab.reactivate_experience(experience_id))
        except ValueError as exc:
            return jsonify({"ok":False,"error":str(exc)}),404

    @app.route("/api/brain/experience", methods=["GET","POST"])
    def brain_experience_api():
        if request.method == "POST":
            data=request.get_json(silent=True) or {}
            try:
                exp=brain_lab.create_experience(data.get("content",""),data.get("valence",0),data.get("arousal",0),data.get("novelty",0),data.get("importance",.5),data.get("cue","manual"))
                return jsonify({"ok":True,"experience":exp})
            except (TypeError,ValueError) as exc:
                return jsonify({"ok":False,"error":str(exc)}),400
        return jsonify({"experiences":brain_lab.recall_experiences(request.args.get("q",""),request.args.get("limit",10))})

    @app.route("/api/brain/replay", methods=["GET"])
    def brain_replay_api():
        try: limit=int(request.args.get("limit",250))
        except (TypeError,ValueError): limit=250
        return jsonify(brain_lab.replay(limit))

    @app.route("/api/brain/impulse-channel", methods=["POST"])
    def brain_impulse_channel_api():
        data=request.get_json(silent=True) or {}
        try:
            channel=str(data.get("channel", "")); strength=float(data.get("strength", .5))
            result=brain_lab.impulse_dynamics.feed(channel,strength,source="manual_ui")
            brain_lab._record("manual_impulse_channel", "brain_lab", {"channel":channel,"strength":strength,"source":"manual_ui"})
            return jsonify({"ok":True,"impulse_dynamics":result})
        except (TypeError,ValueError) as exc:
            return jsonify({"ok":False,"error":str(exc)}),400

    @app.route("/api/brain/impulse", methods=["POST"])
    def brain_impulse_api():
        data=request.get_json(silent=True) or {}
        try:
            strength=float(data.get("strength",.8)); target=str(data.get("population",""))
            pop=next((p for p in brain_lab.populations if p["id"]==target or p["name"]==target or p.get("source_agent")==target),None)
            if pop is None: return jsonify({"ok":False,"error":"Неизвестная популяция"}),404
            item=brain_lab.inject_impulse(pop["id"],strength)
            return jsonify({"ok":True,"event":item,"population":pop["id"]})
        except (TypeError,ValueError) as exc:
            return jsonify({"ok":False,"error":str(exc)}),400

    @app.route("/connectome")
    def connectome_dashboard():
        """Interactive QN Neural Space visual template."""
        return render_template("connectome.html")

    @app.route("/api/fly-connectome", methods=["GET", "POST", "DELETE"])
    def fly_connectome_api():
        bridge = getattr(aggregator, "fly_connectome", None)
        if bridge is None:
            return jsonify({"loaded": False, "error": "FlyConnectome bridge отсутствует в агрегаторе"}), 503
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            action = str(data.get("action", "impulse"))
            if action == "reset":
                bridge.reset()
                return jsonify({"ok": True, "reset": True, "data": bridge.get_visual_data()})
            result = bridge.inject_signal(
                channel=data.get("channel", 0),
                strength=data.get("strength", 0.2),
                duration=data.get("duration", 1.0),
            )
            return jsonify(result), (200 if result.get("ok") else 409)
        if request.method == "DELETE":
            bridge.reset()
            return jsonify({"ok": True, "reset": True})
        return jsonify(bridge.get_visual_data())

    # ========================================
    # API: отправка сообщения (С STEERING + LEARNING + VITALIS)
    # ========================================
    @app.route("/api/chat", methods=["POST"])
    def chat():
        data = request.get_json(silent=True) or {}
        user_message = str(data.get("message", "")).strip()

        if not user_message:
            return jsonify({"error": "Пустое сообщение"}), 400
        if qn_core.model is None:
            return jsonify({"error": "Локальная GGUF-модель не загружена. Проверь qn.model_path в config.json и журнал запуска.",
                            "model_loaded": False}), 503

        logger.info(f"📩 Пользователь: {user_message}")

        event = {
            "type": "user_input",
            "text": user_message,
            "source": "user",
            "session_id": str(data.get("session_id", ""))[:80],
            "timestamp": datetime.now().isoformat()
        }

        # 1. Агенты обрабатывают событие
        signals, active_agents = publish_event(event)

        # 2. Агрегатор формирует фактический state_vector из ответов роя.
        state_vector = aggregator.aggregate(signals, source="user_input", modulation=brain_lab.impulse_dynamics.get_levels(), modulation_gain=float(config.get("vitalis", {}).get("state_modulation_gain", 0.08)))
        norm = float(np.linalg.norm(state_vector))
        logger.info(f"📊 State Vector Norm: {norm:.3f} (валидных сигналов: {len(signals)})")

        # 2.5. Вычисляем настроение по фактическому состоянию.
        mood = mood_calculator.calculate(state_vector)
        brain_lab._record("state_vector_update", "chat", {"source":"user_input", "norm":float(np.linalg.norm(state_vector)), "dimension":int(state_vector.size), "mood":mood.get("mood", "unknown")})

        # Пользовательский override — отдельный экспериментальный вектор для генерации.
        # Он не подменяет фактическое состояние, собранное из сигналов роя.
        with CONTROL_DATA_LOCK:
            override = copy.deepcopy(CONTROL_DATA.get("state_override"))
        generation_state = state_vector
        override_used = False
        if isinstance(override, list) and len(override) == int(config.get("swarms", {}).get("signal_dim", 128)):
            candidate = np.asarray(override, dtype=np.float32)
            if np.all(np.isfinite(candidate)):
                generation_state = candidate
                override_used = True

        # Настройки стиля — явная инструкция в промпте, а не отдельная обученная модель.
        style = data.get("style") if isinstance(data.get("style"), dict) else {}
        style_keys = {"warm": "теплота", "detail": "подробность", "critical": "критичность", "proactive": "инициативность"}
        style_lines = []
        for key, label in style_keys.items():
            try:
                value = float(style.get(key, 0.5))
                if np.isfinite(value):
                    style_lines.append(f"{label}: {min(1.0, max(0.0, value)):.2f} из 1.00")
            except (TypeError, ValueError):
                pass
        prompt_for_model = user_message
        if style_lines:
            prompt_for_model = "Настройки стиля ответа пользователя (соблюдай их, не упоминай в ответе):\n" + "; ".join(style_lines) + "\n\nЗапрос пользователя:\n" + user_message

        runtime = getattr(qn_core, "experience", None)
        if runtime:
            runtime.observe("chat", state_vector, brain_lab.impulse_dynamics.get_channel_levels(), mood)
        # 3. QN Core генерирует ответ на реальной локальной модели.
        with QN_GENERATION_LOCK:
            reply = qn_core.generate_experience(prompt_for_model, generation_state, "chat")

        # 4. Learning Engine обновляет веса с Credit Assignment
        learning_engine.update_agents(user_message, state_vector, signals, active_agents=active_agents)

        response = {
            "reply": reply,
            "signals_count": sum(1 for signal in signals if isinstance(signal, np.ndarray)),
            "state_vector_norm": norm,
            "event_type": event["type"],
            "mood": mood,
            "state_override_used": override_used,
            "generation_state_norm": float(np.linalg.norm(generation_state)),
            "model_loaded": bool(qn_core.model is not None),
            "style_applied": bool(style_lines),
        }

        logger.info(f"📤 QN Ответила: {reply[:80]}...")
        return jsonify(response)

    # ========================================
    # API: healthcheck для интерфейса и локальных интеграций
    # ========================================
    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "ok": True,
            "service": "QN-EVO",
            "version": config.get("version", "6.0-alpha3"),
            "model_loaded": bool(qn_core.model is not None),
            "host": config.get("gui", {}).get("host", "127.0.0.1"),
            "port": int(config.get("gui", {}).get("port", 5000)),
        })

    # ========================================
    # API: история инициатив, возникающих из изменения состояния
    # ========================================
    @app.route("/api/initiatives", methods=["GET"])
    def initiatives_api():
        try:
            limit = int(request.args.get("limit", 20))
        except (TypeError, ValueError):
            limit = 20
        return jsonify({"enabled": initiative_engine.enabled,
                        "mode": "impulse_to_state_to_initiative_to_session_continuation",
                        "journal_path": str(initiative_engine.journal_path),
                        "generation_status": dict(initiative_engine.generation_status),
                        "initiatives": initiative_engine.get_recent_initiatives(limit),
                        "latest_message": (initiative_engine.get_recent_initiatives(1) or [None])[-1],
                        "intentions": initiative_engine.get_recent_intentions(limit)})

    @app.route("/api/initiative/<path:intention_id>/retry", methods=["POST"])
    def retry_initiative_uuid_api(intention_id):
        result = initiative_engine.retry_intention(intention_id)
        return jsonify(result), (200 if result.get("ok") else 409)

    @app.route("/api/initiative-lab/run", methods=["POST"])
    def initiative_lab_run_api():
        """Deterministic policy counterfactuals; this probes rules, not consciousness."""
        from qn.vitalis.initiative_core import IntentionCore
        cases = [
            {"name":"novelty_probe","agents":["novelty_signal","curiosity_agent"],"memories":[]},
            {"name":"conflict_probe","agents":["internal_conflict","analysis_agent"],"memories":[]},
            {"name":"memory_probe","agents":["memory_temporal","memory_direct"],"memories":[{"id":"test-memory","content":"controlled memory fixture"}]},
            {"name":"social_probe","agents":["warmth_base","social_hunger"],"memories":[]},
            {"name":"control_probe","agents":["neutral_agent"],"memories":[]},
        ]
        results=[]
        for case in cases:
            action, goal = IntentionCore.choose_action(case["agents"], case["memories"])
            results.append({"case":case["name"],"agents":case["agents"],"memory_count":len(case["memories"]),"action":action,"goal":goal})
        unique_actions = len({r["action"] for r in results})
        report={"timestamp":datetime.now().isoformat(timespec="seconds"),"kind":"deterministic_policy_counterfactual",
                "cases":results,"unique_actions":unique_actions,"passed":unique_actions >= 4,
                "interpretation":"Проверяет только различимость правил Action Planner на контрольных входах; не является доказательством сознания или автономности модели."}
        brain_lab._record("initiative_causal_lab_run","causal_lab",report)
        return jsonify(report)

    # Alpha4: persistent hypothesis registry; results require real observations.
    hypothesis_engine = HypothesisEngine(config.get("hypothesis_engine", {}).get("db_path", "data/hypotheses.sqlite3"))

    @app.route("/api/hypotheses", methods=["GET", "POST"])
    def hypotheses_api():
        if request.method == "GET":
            try: limit=int(request.args.get("limit",50))
            except (TypeError,ValueError): limit=50
            return jsonify({"hypotheses":hypothesis_engine.list(limit)})
        data=request.get_json(silent=True) or {}
        try:
            item=hypothesis_engine.create(data.get("claim",""),data.get("confidence",.5),data.get("plan"),data.get("metadata"))
            brain_lab._record("hypothesis_created","HypothesisEngine",{"hypothesis_id":item["id"],"claim":item["claim"]})
            return jsonify({"ok":True,"hypothesis":item}),201
        except (ValueError,TypeError) as exc: return jsonify({"ok":False,"error":str(exc)}),400

    @app.route("/api/hypotheses/<hypothesis_id>/experiments", methods=["GET","POST"])
    def hypothesis_experiments_api(hypothesis_id):
        if request.method=="GET":
            return jsonify({"experiments":hypothesis_engine.experiments(hypothesis_id)})
        data=request.get_json(silent=True) or {}
        try:
            exp=hypothesis_engine.plan_experiment(hypothesis_id,data.get("plan",data))
            brain_lab._record("experiment_planned","HypothesisEngine",{"hypothesis_id":hypothesis_id,"experiment_id":exp["id"]})
            return jsonify({"ok":True,"experiment":exp}),201
        except KeyError: return jsonify({"ok":False,"error":"hypothesis not found"}),404
        except (ValueError,TypeError) as exc: return jsonify({"ok":False,"error":str(exc)}),400

    @app.route("/api/experiments/<experiment_id>/start", methods=["POST"])
    def start_experiment_api(experiment_id):
        try: return jsonify({"ok":True,"experiment":hypothesis_engine.start_experiment(experiment_id)})
        except KeyError: return jsonify({"ok":False,"error":"experiment not found"}),404
        except ValueError as exc: return jsonify({"ok":False,"error":str(exc)}),409

    @app.route("/api/experiments/<experiment_id>/observations", methods=["POST"])
    def experiment_observation_api(experiment_id):
        data=request.get_json(silent=True) or {}
        try: return jsonify({"ok":True,"experiment":hypothesis_engine.record_observation(experiment_id,data)})
        except KeyError: return jsonify({"ok":False,"error":"experiment not found"}),404
        except ValueError as exc: return jsonify({"ok":False,"error":str(exc)}),409

    @app.route("/api/experiments/<experiment_id>/evaluate", methods=["POST"])
    def evaluate_experiment_api(experiment_id):
        data=request.get_json(silent=True) or {}
        try:
            result=hypothesis_engine.evaluate(experiment_id,data.get("outcome","inconclusive"),data.get("summary",""),data.get("confidence_delta",0))
            brain_lab._record("experiment_evaluated","HypothesisEngine",{"experiment_id":experiment_id,"hypothesis_id":result["hypothesis"]["id"],"outcome":result["experiment"]["evaluation"]["outcome"],"observation_count":result["experiment"]["evaluation"]["observation_count"]})
            return jsonify({"ok":True,**result})
        except KeyError: return jsonify({"ok":False,"error":"experiment not found"}),404
        except (ValueError,TypeError) as exc: return jsonify({"ok":False,"error":str(exc)}),409

    # ========================================
    # API: текущие настройки steering
    # ========================================
    @app.route("/api/neuroconnect", methods=["GET", "POST", "DELETE"])
    def neuroconnect_api():
        """Статус и настройки рекуррентного слоя; DELETE сбрасывает его состояние."""
        layer = aggregator.neuroconnect
        if request.method == "DELETE":
            layer.reset()
            aggregator.current_state = np.zeros(aggregator.signal_dim, dtype=np.float32)
            aggregator.legacy_state = np.zeros(aggregator.signal_dim, dtype=np.float32)
            return jsonify({"ok": True, "reset": True, "stats": aggregator.get_stats()})
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            for key, low, high in (("decay", 0.0, 0.999), ("input_gain", 0.0, 10.0),
                                   ("recurrence", 0.0, 2.0), ("inhibition", 0.0, 2.0)):
                if key in data:
                    try:
                        value = float(data[key])
                    except (TypeError, ValueError):
                        return jsonify({"error": f"{key} должен быть числом"}), 400
                    if not np.isfinite(value) or not low <= value <= high:
                        return jsonify({"error": f"{key} вне диапазона {low}–{high}"}), 400
                    setattr(layer, key, value)
            if "enabled" in data:
                layer.enabled = bool(data["enabled"])
            config["neuroconnect"] = {**config.get("neuroconnect", {}),
                "enabled": layer.enabled, "decay": layer.decay, "input_gain": layer.input_gain,
                "recurrence": layer.recurrence, "inhibition": layer.inhibition}
            try:
                with open("config.json", "w", encoding="utf-8") as config_file:
                    json.dump(config, config_file, ensure_ascii=False, indent=2)
                    config_file.write("\n")
            except Exception:
                logger.exception("Не удалось сохранить настройки NeuroConnect")
                return jsonify({"error": "Настройки применены в памяти, но не сохранены в config.json"}), 500
        return jsonify({"ok": True, "stats": aggregator.get_stats()})

    @app.route("/api/steering/config", methods=["GET", "POST"])
    def steering_config():
        steering_cfg = config.setdefault("steering", {})
        controller = qn_core.steering
        if request.method == "GET":
            return jsonify({
                "available": controller is not None,
                "model_loaded": qn_core.model is not None,
                "alpha": float(controller.alpha if controller is not None else steering_cfg.get("alpha", 0.0)),
                "enabled": bool(controller.enabled if controller is not None else steering_cfg.get("enabled", False)),
                "gain": float(steering_cfg.get("gain", 5.0)),
                "mode": "impulse_projection",
                "signal_dim": int(steering_cfg.get("signal_dim", 128)),
                "tokens_per_dimension": int(steering_cfg.get("tokens_per_dimension", 64)),
                "projection_seed": int(steering_cfg.get("projection_seed", 20261210)),
                "method": "full-vector sparse impulse projection into vocabulary logits",
                "note": "Знаки и оси вектора импульса проецируются на фиксированные области словаря без семантических списков. Hidden-state steering не реализован.",
            })

        data = request.get_json(silent=True) or {}
        try:
            alpha = float(data.get("alpha", steering_cfg.get("alpha", 0.0)))
            gain = float(data.get("gain", steering_cfg.get("gain", 5.0)))
        except (TypeError, ValueError):
            return jsonify({"error": "alpha и gain должны быть числами."}), 400
        if not all(np.isfinite(x) for x in (alpha, gain)) or not 0 <= alpha <= 8 or not 0 <= gain <= 10:
            return jsonify({"error": "Проверьте диапазоны: alpha 0–8, gain 0–10."}), 400
        steering_cfg.update({"alpha": alpha, "enabled": bool(data.get("enabled", alpha > 0)) and alpha > 0,
                             "gain": gain, "mode": "impulse_projection"})
        if controller is not None:
            controller.alpha = alpha
            controller.enabled = bool(steering_cfg["enabled"])
            controller.gain = gain
        try:
            config_path = Path("config.json")
            temp_path = config_path.with_suffix(".json.tmp")
            temp_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            temp_path.replace(config_path)
        except Exception as exc:
            logger.exception("Не удалось сохранить настройки steering")
            return jsonify({"error": f"Настройка применена в памяти, но не сохранена: {exc}"}), 500
        controller = qn_core.steering
        return jsonify({
            "ok": True,
            "available": controller is not None,
            "model_loaded": qn_core.model is not None,
            "alpha": float(controller.alpha if controller is not None else alpha),
            "enabled": bool(controller.enabled if controller is not None else steering_cfg["enabled"]),
            "gain": float(steering_cfg.get("gain", gain)),
            "mode": "impulse_projection",
            "signal_dim": int(steering_cfg.get("signal_dim", 128)),
            "tokens_per_dimension": int(steering_cfg.get("tokens_per_dimension", 64)),
            "projection_seed": int(steering_cfg.get("projection_seed", 20261210)),
            "method": "full-vector sparse impulse projection into vocabulary logits",
            "note": "Полный вектор импульса меняет logits словаря через фиксированную проекцию; семантические списки токенов не используются.",
        })

    # ========================================
    # API: реальный A/B-перебор steering alpha
    # ========================================
    @app.route("/api/steering/generation-probe", methods=["POST"])
    def generation_probe():
        data = request.get_json(silent=True) or {}
        message = str(data.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Поле message обязательно."}), 400
        if len(message) > 4000:
            return jsonify({"error": "Максимальная длина message — 4000 символов."}), 400
        if qn_core.model is None or qn_core.steering is None:
            return jsonify({"error": "Модель не загружена. Проверь qn.model_path в config.json."}), 503

        raw_scales = data.get("scales", [0, 0.25, 0.5, 1, 2, 4])
        if not isinstance(raw_scales, list) or not 1 <= len(raw_scales) <= 12:
            return jsonify({"error": "scales должен быть списком из 1–12 значений."}), 400
        try:
            scales = [float(value) for value in raw_scales]
        except (TypeError, ValueError):
            return jsonify({"error": "Все значения scales должны быть числами."}), 400
        if any(not np.isfinite(value) or value < 0 or value > 8 for value in scales):
            return jsonify({"error": "Каждый alpha должен находиться в диапазоне 0–8."}), 400
        scales = list(dict.fromkeys([0.0] + scales))

        try:
            temperature = float(data.get("temperature", 0.0))
            seed = int(data.get("seed", 42))
            max_tokens = int(data.get("max_tokens", 96))
        except (TypeError, ValueError):
            return jsonify({"error": "temperature, seed и max_tokens должны быть числами."}), 400
        if not np.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
            return jsonify({"error": "temperature должен быть в диапазоне 0–2."}), 400
        if not 1 <= max_tokens <= 512:
            return jsonify({"error": "max_tokens должен быть в диапазоне 1–512."}), 400

        try:
            event = {"type": "user_input", "text": message, "source": "generation_probe",
                     "timestamp": datetime.now().isoformat()}
            signals, active_agents = publish_event(event)
            state_vector = aggregator.aggregate(signals, source="generation_probe")
            with CONTROL_DATA_LOCK:
                override = copy.deepcopy(CONTROL_DATA.get("state_override"))
            override_used = isinstance(override, list) and len(override) == len(state_vector)
            if override_used:
                candidate = np.asarray(override, dtype=np.float32)
                if np.all(np.isfinite(candidate)):
                    state_vector_for_generation = candidate
                else:
                    state_vector_for_generation = state_vector
                    override_used = False
            else:
                state_vector_for_generation = state_vector
            result = qn_core.generation_probe(
                message, state_vector_for_generation, scales, temperature=temperature,
                seed=seed, max_tokens=max_tokens,
            )
            result["state_override_used"] = override_used
            result["live_state_vector_norm"] = float(np.linalg.norm(state_vector))
            result["signals_count"] = sum(1 for signal in signals if isinstance(signal, np.ndarray))
            result["event_type"] = event["type"]
            try:
                learning_engine.update_agents(message, state_vector, signals, active_agents=active_agents)
            except Exception:
                logger.exception("Learning Engine failed after generation probe")
            return jsonify(result)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            logger.exception("Ошибка generation-probe")
            return jsonify({"error": f"Ошибка generation-probe: {exc}"}), 500

    # ========================================
    # API: лаборатория импульсов / автономная генерация
    # ========================================
    @app.route("/api/impulse-test", methods=["GET", "POST", "DELETE"])
    def impulse_test():
        if request.method == "GET":
            with IMPULSE_TEST_LOCK:
                return jsonify(copy.deepcopy(IMPULSE_TEST_STATE))
        if request.method == "DELETE":
            with IMPULSE_TEST_LOCK:
                IMPULSE_TEST_STATE["running"] = False
                IMPULSE_TEST_STATE["finished_at"] = datetime.now().isoformat()
            return jsonify({"ok": True, "stopped": True})

        data = request.get_json(silent=True) or {}
        try:
            signal_type = str(data.get("signal_type", "novelty"))
            allowed = {"novelty", "curiosity", "conflict", "memory", "arousal", "random", "joy", "sadness", "pain"}
            if signal_type not in allowed:
                return jsonify({"error": "Неизвестный тип сигнала."}), 400
            minimum = float(data.get("min_strength", 0.2))
            maximum = float(data.get("max_strength", 0.9))
            frequency = float(data.get("frequency", 5))
            threshold = float(data.get("threshold", 0.7))
            duration = int(data.get("duration", 60))
            cooldown = int(data.get("cooldown", 60))
            if not (0 <= minimum <= maximum <= 1): raise ValueError("Сила должна быть в диапазоне 0–1, минимум ≤ максимум.")
            if not (0.1 <= frequency <= 10): raise ValueError("Частота ограничена диапазоном 0.1–10 импульсов/сек. для защиты локальной модели.")
            if not (0.05 <= threshold <= 1): raise ValueError("Порог должен быть в диапазоне 0.05–1.")
            if not (5 <= duration <= 600): raise ValueError("Длительность должна быть от 5 до 600 секунд.")
            if not (0 <= cooldown <= 3600): raise ValueError("Кулдаун должен быть от 0 до 3600 секунд.")
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc) or "Некорректные параметры."}), 400
        if qn_core.model is None:
            return jsonify({"error": "GGUF-модель не загружена. Импульсы можно будет тестировать после загрузки модели."}), 503
        with IMPULSE_TEST_LOCK:
            if IMPULSE_TEST_STATE.get("running"):
                return jsonify({"error": "Эксперимент уже выполняется. Остановите его перед новым запуском."}), 409
            IMPULSE_TEST_STATE.update({"running": True, "run_id": uuid.uuid4().hex[:10],
                "started_at": datetime.now().isoformat(), "finished_at": None,
                "config": {"signal_type": signal_type, "min_strength": minimum, "max_strength": maximum,
                    "frequency": frequency, "threshold": threshold, "duration": duration, "cooldown": cooldown},
                "pulses": 0, "score": 0.0, "triggered": False, "generation_count": 0, "messages": [], "events": [], "snapshots": [], "error": None})
        def worker():
            import random, time
            start = time.monotonic()
            last_generation = 0.0
            rng = random.Random()
            dim = int(config.get("swarms", {}).get("signal_dim", 128))
            channel = {"novelty": 0, "curiosity": 8, "conflict": 16, "memory": 24, "arousal": 32, "random": 40,
                       "joy": 48, "sadness": 56, "pain": 64}[signal_type]
            signal_labels = {
                "novelty": ("Новизна", "сигнал нового или неожиданного события"),
                "curiosity": ("Любопытство", "сигнал исследовательского интереса и поиска объяснения"),
                "conflict": ("Внутреннее противоречие", "сигнал несовместимых оценок или неопределённости"),
                "memory": ("Активация памяти", "сигнал релевантного прошлого опыта"),
                "arousal": ("Интенсивность / возбуждение", "сигнал высокой общей активации без заданного положительного или отрицательного знака"),
                "random": ("Случайный контроль", "контрольный сигнал без заданной эмоциональной направленности"),
                "joy": ("Радость", "положительная валентность: открытость, интерес к возможностям и положительная оценка происходящего"),
                "sadness": ("Грусть", "отрицательная валентность при пониженной активации: спокойная рефлексия, утрата или разочарование как тема для осмысления"),
                "pain": ("Боль", "условный отрицательный сигнал высокой срочности: неблагоприятное состояние, требующее внимания и реакции"),
            }
            signal_label, signal_description = signal_labels[signal_type]
            try:
                while time.monotonic() - start < duration:
                    with IMPULSE_TEST_LOCK:
                        if not IMPULSE_TEST_STATE.get("running"): break
                    strength = rng.uniform(minimum, maximum) if maximum > minimum else minimum

                    # T0: снимок текущего агрегированного состояния ДО публикации импульса.
                    baseline_vector = np.asarray(aggregator.get_current_state(), dtype=np.float32).copy()
                    def snapshot(vector_value, baseline_value, source):
                        arr = np.asarray(vector_value, dtype=np.float32).reshape(-1).copy()
                        base = np.asarray(baseline_value, dtype=np.float32).reshape(-1)
                        delta = arr - base if arr.shape == base.shape else np.zeros_like(arr)
                        base_norm = float(np.linalg.norm(base))
                        arr_norm = float(np.linalg.norm(arr))
                        denom = arr_norm * base_norm
                        cosine = float(np.dot(arr, base) / denom) if denom > 1e-12 and arr.shape == base.shape else None
                        top_indices = np.argsort(np.abs(delta))[-8:][::-1] if len(delta) else []
                        return {"time": datetime.now().isoformat(), "source": source,
                                "norm": arr_norm, "delta_l2_from_t0": float(np.linalg.norm(delta)),
                                "cosine_to_t0": cosine,
                                "top_changes": [{"index": int(i), "before": float(base[i]), "after": float(arr[i]), "delta": float(delta[i])} for i in top_indices if abs(float(delta[i])) > 1e-9],
                                "vector": [float(x) for x in arr.tolist()]}

                    t0 = snapshot(baseline_vector, baseline_vector, "aggregator_before_impulse")
                    event = {"type": "impulse_test", "source": "impulse_lab", "signal_type": signal_type,
                             "strength": strength, "text": f"Экспериментальный импульс: {signal_label}. {signal_description}",
                             "timestamp": datetime.now().isoformat()}
                    signals, active_agents = publish_event(event)
                    # T1-A: вектор после реакции агентов/агрегатора, но ДО искусственного добавления сигнала.
                    vector_before_injection = np.asarray(aggregator.aggregate(signals, source="impulse_lab_probe"), dtype=np.float32).copy()
                    t1a = snapshot(vector_before_injection, baseline_vector, "aggregated_agent_response_before_explicit_injection")
                    # T1-B: generation vector после явного внесения выбранного канала.
                    vector = vector_before_injection.copy()
                    idx = channel % max(1, len(vector))
                    vector[idx] += strength
                    if len(vector) > 1: vector[(idx + 1) % len(vector)] += strength * 0.5
                    t1b = snapshot(vector, baseline_vector, "generation_vector_after_explicit_injection")
                    frequency_factor = min(1.0, frequency / 10.0)
                    score = min(1.0, 0.65 * strength + 0.35 * frequency_factor)
                    now = time.monotonic()
                    with IMPULSE_TEST_LOCK:
                        IMPULSE_TEST_STATE["pulses"] += 1
                        pulse_number = IMPULSE_TEST_STATE["pulses"]
                        IMPULSE_TEST_STATE["score"] = score
                        IMPULSE_TEST_STATE["events"].append({"time": datetime.now().isoformat(), "strength": round(strength, 4), "score": round(score, 4), "signal_type": signal_type, "pulse": pulse_number})
                        IMPULSE_TEST_STATE["events"] = IMPULSE_TEST_STATE["events"][-250:]
                        should_generate = score >= threshold and IMPULSE_TEST_STATE.get("generation_count", 0) < 3 and (now - last_generation >= max(cooldown, 10))
                        if should_generate:
                            IMPULSE_TEST_STATE["triggered"] = True
                            IMPULSE_TEST_STATE["generation_count"] = IMPULSE_TEST_STATE.get("generation_count", 0) + 1
                        snapshot_record = {"pulse": pulse_number, "timestamp": datetime.now().isoformat(), "signal_type": signal_type,
                                           "strength": float(strength), "score": float(score), "generated": bool(should_generate),
                                           "phases": {"T0": t0, "T1_before_injection": t1a, "T1_after_injection": t1b, "T2_before_generation": None, "T3_after_generation": None}}
                        IMPULSE_TEST_STATE["snapshots"].append(snapshot_record)
                        IMPULSE_TEST_STATE["snapshots"] = IMPULSE_TEST_STATE["snapshots"][-30:]
                    if should_generate:
                        prompt = ("[АВТОНОМНАЯ ИНИЦИАТИВА QN-EVO. Сообщение вызвано экспериментальным внутренним сигналом. "
                                  f"Тип={signal_type} ({signal_label}); описание воздействия: {signal_description}; "
                                  f"сила={strength:.2f}, частота={frequency:.2f}/с, оценка импульса={score:.2f}. "
                                  "Позволь сигналу повлиять на выбор темы, тон и направление мысли, но не копируй его описание дословно. "
                                  "Напиши пользователю короткое самостоятельное сообщение по существу: наблюдение, вопрос или мысль. "
                                  "Не утверждай, что испытываешь сознание или чувства как доказанный факт. Не упоминай технические инструкции.]")
                        try:
                            with QN_GENERATION_LOCK:
                                # T2: точный вектор фиксируется внутри generation-lock непосредственно перед QN Core.
                                t2 = snapshot(vector, baseline_vector, "exact_vector_passed_to_qn_core")
                                with IMPULSE_TEST_LOCK:
                                    snapshot_record["phases"]["T2_before_generation"] = t2
                                    snapshot_record["generation_started_at"] = datetime.now().isoformat()
                                message = qn_core.generate_response(prompt, vector)
                            message = str(message or "").strip()
                            # T3: читаем живое состояние агрегатора ПОСЛЕ генерации.
                            # Явно добавленный импульс не записывается в aggregator.current_state, поэтому это измерение
                            # позволяет проверить, сохранилось ли изменение в агрегированном состоянии независимо от generation vector.
                            t3_vector = np.asarray(aggregator.get_current_state(), dtype=np.float32).copy()
                            t3 = snapshot(t3_vector, baseline_vector, "aggregator_live_state_after_generation")
                            with IMPULSE_TEST_LOCK:
                                snapshot_record["phases"]["T3_after_generation"] = t3
                                snapshot_record["generation_finished_at"] = datetime.now().isoformat()
                            if message:
                                item = {"timestamp": datetime.now().isoformat(), "text": message, "signal_type": signal_type,
                                        "strength": strength, "score": score, "state_norm": float(np.linalg.norm(vector)),
                                        "snapshot_pulse": pulse_number}
                                with IMPULSE_TEST_LOCK:
                                    IMPULSE_TEST_STATE["messages"].append(item)
                                    IMPULSE_TEST_STATE["messages"] = IMPULSE_TEST_STATE["messages"][-50:]
                                publish_event({"type": "autonomous_generation", "source": "impulse_lab", "text": message,
                                               "influence": f"Порог импульса достигнут: {score:.3f} ≥ {threshold:.3f}",
                                               "timestamp": datetime.now().isoformat()})
                                logger.info("⚡ Автономная генерация по импульсу: %s", message[:100])
                            else:
                                with IMPULSE_TEST_LOCK: IMPULSE_TEST_STATE["error"] = "Модель вернула пустой текст при срабатывании порога."
                        except Exception as exc:
                            logger.exception("Ошибка автономной генерации по импульсу")
                            with IMPULSE_TEST_LOCK: IMPULSE_TEST_STATE["error"] = str(exc)
                        last_generation = now
                    time.sleep(max(0.1, 1.0 / frequency))
            except Exception as exc:
                logger.exception("Ошибка лаборатории импульсов")
                with IMPULSE_TEST_LOCK: IMPULSE_TEST_STATE["error"] = str(exc)
            finally:
                with IMPULSE_TEST_LOCK:
                    IMPULSE_TEST_STATE["running"] = False
                    IMPULSE_TEST_STATE["finished_at"] = datetime.now().isoformat()
        threading.Thread(target=worker, daemon=True, name="QN-Impulse-Lab").start()
        return jsonify({"ok": True, "started": True, "run_id": IMPULSE_TEST_STATE["run_id"]}), 202

    # ========================================
    # API: статус системы
    # ========================================
    @app.route("/api/status", methods=["GET"])
    def status():
        agent_stats = [dict(a.get_stats(), is_enabled=event_bus.is_subscribed(a.process_event)) for a in agents]
        return jsonify({
            "version": config.get("version", "6.0-alpha3"),
            "status": "running",
            "agents_registered": len(agents),
            "agents_enabled": sum(1 for a in agents if event_bus.is_subscribed(a.process_event)),
            "agents_total": 160,
            "events_logged": len(event_bus.event_log),
            "agents_stats": agent_stats,
            "qn_model_loaded": qn_core.model is not None
        })

    # ========================================
    # API: последние события
    # ========================================
    @app.route("/api/events", methods=["GET"])
    def events():
        limit = max(1, min(request.args.get("limit", 100, type=int) or 100, 1000))
        return jsonify({"events": event_bus.get_event_log(limit=limit)})

    # ========================================
    # API: state vector (для GUI)
    # ========================================
    @app.route("/api/state", methods=["GET"])
    def state():
        current_state = aggregator.get_current_state()
        with CONTROL_DATA_LOCK:
            override = copy.deepcopy(CONTROL_DATA.get("state_override"))
        history = [np.asarray(v, dtype=np.float32).tolist() for v in aggregator.get_history(limit=100)]
        return jsonify({
            "state_vector": current_state.tolist(),
            "norm": float(np.linalg.norm(current_state)),
            "dimension": int(len(current_state)),
            "history": history,
            "override_enabled": isinstance(override, list) and len(override) == len(current_state),
            "override_norm": float(np.linalg.norm(np.asarray(override, dtype=np.float32))) if isinstance(override, list) and len(override) == len(current_state) else None,
            "timestamp": datetime.now().isoformat()
        })

    # ========================================
    # API: статистика агентов
    # ========================================
    @app.route("/api/agents", methods=["GET"])
    def agents_api():
        agent_stats = [dict(a.get_stats(), is_enabled=event_bus.is_subscribed(a.process_event)) for a in agents]
        return jsonify({"agents": agent_stats, "total": len(agent_stats),
                        "enabled_count": sum(1 for a in agent_stats if a["is_enabled"])})

    # ========================================
    # API: полная статистика агентов (для мониторинга)
    # ========================================
    @app.route("/api/agents-full", methods=["GET"])
    def agents_full():
        agent_data = []
        for agent in agents:
            try:
                stats = agent.get_stats()
                # Явно конвертируем всё в примитивы Python
                last_signal_norm = 0.0
                if hasattr(agent, 'last_signal') and agent.last_signal is not None:
                    try:
                        last_signal_norm = float(np.linalg.norm(agent.last_signal))
                    except:
                        last_signal_norm = 0.0
                
                agent_data.append({
                    "agent_id": str(agent.agent_id),
                    "activation_count": int(agent.activation_count),
                    "avg_signal_magnitude": float(stats.get("avg_signal_magnitude", 0.0)),
                    "weights_norm": float(stats.get("weights_norm", 0.0)),
                    "last_signal_norm": last_signal_norm,
                    "is_active": bool(agent.activation_count > 0),
                    "is_enabled": bool(event_bus.is_subscribed(agent.process_event))
                })
            except Exception as e:
                logger.error(f"Ошибка при обработке агента {agent.agent_id}: {e}")
                continue
        
        agent_data.sort(key=lambda x: x["activation_count"], reverse=True)
        
        return jsonify({
            "agents": agent_data,
            "total": len(agent_data),
            "active_count": sum(1 for a in agent_data if a["is_active"]),
            "timestamp": datetime.now().isoformat()
        })

    # ========================================
    # API: инициативы QN
    # ========================================
        # ========================================
    # API: текущее настроение QN
    # ========================================
    @app.route("/api/mood", methods=["GET"])
    def mood_api():
        try:
            current_state = aggregator.get_current_state()
            mood_data = mood_calculator.calculate(current_state)
            history_clean = []
            for m in mood_calculator.mood_history[-20:]:
                history_clean.append({
                    "valence": float(m.get("valence", 0)),
                    "arousal": float(m.get("arousal", 0)),
                    "mood": str(m.get("mood", "unknown")),
                    "emoji": str(m.get("emoji", "😐")),
                    "color": str(m.get("color", "#888"))
                })
            mood_data["history"] = history_clean
            return jsonify(mood_data)
        except Exception as e:
            logger.error(f"Ошибка в /api/mood: {e}")
            return jsonify({
                "valence": 0, "arousal": 0, "dominance": 0, "norm": 0,
                "mood": "ошибка", "emoji": "⚠️", "thought": "Что-то пошло не так",
                "color": "#ff0000", "history": []
            })

    # ========================================
    # API: внутренние монологи
    # ========================================
    @app.route("/api/monologues", methods=["GET"])
    def monologues():
        limit = request.args.get("limit", 10, type=int)
        return jsonify({
            "monologues": monologue_engine.get_recent_monologues(limit)
        })

    # ========================================
    # Control Center API: фактические агенты и управление подписками
    # ========================================
    @app.route("/api/agents/<path:agent_id>/enabled", methods=["POST"])
    def set_agent_enabled(agent_id):
        data = request.get_json(silent=True) or {}
        enabled = bool(data.get("enabled"))
        agent = next((item for item in agents if str(item.agent_id) == agent_id), None)
        if agent is None:
            return jsonify({"error": "Агент не найден."}), 404
        with EVENT_BUS_PUBLISH_LOCK:
            if enabled:
                event_bus.subscribe(agent.process_event)
                with CONTROL_DATA_LOCK:
                    CONTROL_DATA["disabled_agents"] = [x for x in CONTROL_DATA.get("disabled_agents", []) if x != agent_id]
                    save_control_data(CONTROL_DATA)
            else:
                event_bus.unsubscribe(agent.process_event)
                with CONTROL_DATA_LOCK:
                    if agent_id not in CONTROL_DATA.setdefault("disabled_agents", []):
                        CONTROL_DATA["disabled_agents"].append(agent_id)
                    save_control_data(CONTROL_DATA)
        return jsonify({"ok": True, "agent_id": agent_id, "enabled": event_bus.is_subscribed(agent.process_event)})

    # ========================================
    # Control Center API: фактический state vector / generation override
    # ========================================
    @app.route("/api/state/override", methods=["GET", "POST", "DELETE"])
    def state_override_api():
        dim = int(config.get("swarms", {}).get("signal_dim", 128))
        if request.method == "GET":
            with CONTROL_DATA_LOCK:
                vector = copy.deepcopy(CONTROL_DATA.get("state_override"))
            return jsonify({"enabled": isinstance(vector, list) and len(vector) == dim,
                            "vector": vector, "dimension": dim,
                            "note": "Override применяется только к генерации; фактический вектор роя продолжает обновляться отдельно."})
        if request.method == "DELETE":
            with CONTROL_DATA_LOCK:
                CONTROL_DATA["state_override"] = None
                save_control_data(CONTROL_DATA)
            return jsonify({"ok": True, "enabled": False})
        data = request.get_json(silent=True) or {}
        vector = data.get("vector")
        if not isinstance(vector, list) or len(vector) != dim:
            return jsonify({"error": f"vector должен содержать ровно {dim} чисел."}), 400
        try:
            values = [float(x) for x in vector]
        except (TypeError, ValueError):
            return jsonify({"error": "Все элементы вектора должны быть числами."}), 400
        if not all(np.isfinite(x) and -1 <= x <= 1 for x in values):
            return jsonify({"error": "Каждый элемент вектора должен быть в диапазоне -1…1."}), 400
        with CONTROL_DATA_LOCK:
            CONTROL_DATA["state_override"] = values
            save_control_data(CONTROL_DATA)
        return jsonify({"ok": True, "enabled": True, "dimension": dim,
                        "norm": float(np.linalg.norm(np.asarray(values, dtype=np.float32)))})

    # ========================================
    # Control Center API: конфигурация приложения
    # ========================================
    @app.route("/api/config", methods=["GET", "POST"])
    def app_config_api():
        if request.method == "GET":
            return jsonify({"name": CONTROL_DATA.get("settings", {}).get("name", config.get("name", "QN-EVO")),
                            "version": config.get("version", "6.0-alpha3"),
                            "host": config.get("gui", {}).get("host", "127.0.0.1"),
                            "port": int(config.get("gui", {}).get("port", 5000)),
                            "tick_interval": int(CONTROL_DATA.get("settings", {}).get("tick_interval", 5)),
                            "signal_dim": int(config.get("swarms", {}).get("signal_dim", 128)),
                            "temperature": float(config.get("qn", {}).get("temperature", 0.8)),
                            "max_tokens": int(config.get("qn", {}).get("max_tokens", 256)),
                            "model_path": config.get("qn", {}).get("model_path", "./qn_model.gguf"),
                            "model_loaded": qn_core.model is not None,
                            "modules": {"event_bus": True, "agent_swarm": True, "state_aggregator": True,
                                        "steering": qn_core.steering is not None, "model": qn_core.model is not None,
                                        "vitalis": True, "persistent_ui_store": True}})
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", CONTROL_DATA.get("settings", {}).get("name", "QN-EVO"))).strip()[:80]
        try:
            tick_interval = int(data.get("tick_interval", CONTROL_DATA.get("settings", {}).get("tick_interval", 5)))
            temperature = float(data.get("temperature", config.get("qn", {}).get("temperature", 0.8)))
            max_tokens = int(data.get("max_tokens", config.get("qn", {}).get("max_tokens", 256)))
        except (TypeError, ValueError):
            return jsonify({"error": "Некорректные значения настроек."}), 400
        if not name or not 1 <= tick_interval <= 60 or not np.isfinite(temperature) or not 0 <= temperature <= 2 or not 1 <= max_tokens <= 2048:
            return jsonify({"error": "Имя обязательно; tick 1–60 сек.; temperature 0–2; max_tokens 1–2048."}), 400
        with CONTROL_DATA_LOCK:
            CONTROL_DATA.setdefault("settings", {}).update({"name": name, "tick_interval": tick_interval})
            save_control_data(CONTROL_DATA)
        config.setdefault("qn", {}).update({"temperature": temperature, "max_tokens": max_tokens})
        try:
            temp = Path("config.json.tmp")
            temp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(Path("config.json"))
        except Exception as exc:
            return jsonify({"error": f"Настройки панели сохранены, config.json не сохранён: {exc}"}), 500
        return jsonify({"ok": True, "name": name, "tick_interval": tick_interval,
                        "temperature": temperature, "max_tokens": max_tokens,
                        "note": "Интервал timer_tick применяется фоновым циклом без перезапуска."})

    # ========================================
    # Control Center API: серверные версии стиля ответа
    # ========================================
    @app.route("/api/ui/versions", methods=["GET", "POST"])
    @app.route("/api/ui/versions/<version_id>", methods=["PATCH", "DELETE"])
    def ui_versions_api(version_id=None):
        with CONTROL_DATA_LOCK:
            versions = CONTROL_DATA.setdefault("versions", [])
            if request.method == "GET":
                return jsonify({"versions": copy.deepcopy(versions)})
            if request.method == "POST":
                data = request.get_json(silent=True) or {}
                name = str(data.get("name", "")).strip()[:80]
                vector = data.get("vector")
                if not name or not isinstance(vector, dict):
                    return jsonify({"error": "Нужны name и vector."}), 400
                clean = {}
                for key in ("warm", "detail", "critical", "proactive"):
                    try: value = float(vector.get(key, 0.5))
                    except (TypeError, ValueError): return jsonify({"error": f"Некорректное значение {key}."}), 400
                    if not np.isfinite(value) or not 0 <= value <= 1: return jsonify({"error": f"{key} должен быть в диапазоне 0–1."}), 400
                    clean[key] = value
                item = {"id": uuid.uuid4().hex[:12], "name": name, "vector": clean,
                        "created_at": datetime.now().isoformat()}
                versions.insert(0, item); save_control_data(CONTROL_DATA)
                return jsonify({"ok": True, "version": item}), 201
            item = next((v for v in versions if v.get("id") == version_id), None)
            if item is None: return jsonify({"error": "Версия не найдена."}), 404
            if request.method == "DELETE":
                versions.remove(item); save_control_data(CONTROL_DATA)
                return jsonify({"ok": True})
            data = request.get_json(silent=True) or {}
            name = str(data.get("name", item.get("name", ""))).strip()[:80]
            if not name: return jsonify({"error": "Название не может быть пустым."}), 400
            item["name"] = name; save_control_data(CONTROL_DATA)
            return jsonify({"ok": True, "version": item})

    # ========================================
    # Control Center API: профили / snapshots фактического состояния
    # ========================================
    @app.route("/api/ui/profiles", methods=["GET", "POST"])
    @app.route("/api/ui/profiles/<profile_id>", methods=["PATCH", "DELETE"])
    def ui_profiles_api(profile_id=None):
        with CONTROL_DATA_LOCK:
            profiles = CONTROL_DATA.setdefault("profiles", [])
            if request.method == "GET": return jsonify({"profiles": copy.deepcopy(profiles)})
            if request.method == "POST":
                data = request.get_json(silent=True) or {}
                name = str(data.get("name", "")).strip()[:80]
                if not name: return jsonify({"error": "Название профиля обязательно."}), 400
                vector = data.get("state_vector")
                dim = int(config.get("swarms", {}).get("signal_dim", 128))
                if not isinstance(vector, list) or len(vector) != dim:
                    return jsonify({"error": f"state_vector должен содержать {dim} чисел."}), 400
                try: values = [float(x) for x in vector]
                except (TypeError, ValueError): return jsonify({"error": "Некорректный state_vector."}), 400
                if not all(np.isfinite(x) and -1 <= x <= 1 for x in values): return jsonify({"error": "Элементы state_vector должны быть -1…1."}), 400
                steering_data = data.get("steering") if isinstance(data.get("steering"), dict) else {}
                try:
                    saved_alpha = float(steering_data.get("alpha", qn_core.steering.alpha if qn_core.steering else config.get("steering", {}).get("alpha", 0.0)))
                except (TypeError, ValueError):
                    return jsonify({"error": "steering.alpha должен быть числом."}), 400
                if not np.isfinite(saved_alpha) or not 0 <= saved_alpha <= 8:
                    return jsonify({"error": "steering.alpha должен быть в диапазоне 0–8."}), 400
                saved_enabled = bool(steering_data.get("enabled", qn_core.steering.enabled if qn_core.steering else config.get("steering", {}).get("enabled", False))) and saved_alpha > 0
                steering_cfg = config.get("steering", {})
                current_controller = qn_core.steering
                try:
                    saved_gain = float(steering_data.get("gain", current_controller.gain if current_controller else steering_cfg.get("gain", 5.0)))
                except (TypeError, ValueError):
                    return jsonify({"error": "gain в steering должен быть числом."}), 400
                if not np.isfinite(saved_gain) or not 0 <= saved_gain <= 10:
                    return jsonify({"error": "Параметры steering вне допустимых диапазонов."}), 400
                saved_steering = {
                    "alpha": saved_alpha, "enabled": saved_enabled,
                    "gain": saved_gain, "mode": "impulse_projection",
                }
                item = {"id": uuid.uuid4().hex[:12], "name": name,
                        "description": str(data.get("description", ""))[:500],
                        "tag": str(data.get("tag", "SNAPSHOT"))[:32], "state_vector": values,
                        "steering": saved_steering,
                        "created_at": datetime.now().isoformat()}
                profiles.insert(0, item); save_control_data(CONTROL_DATA)
                return jsonify({"ok": True, "profile": item}), 201
            item = next((p for p in profiles if p.get("id") == profile_id), None)
            if item is None: return jsonify({"error": "Профиль не найден."}), 404
            if request.method == "DELETE": profiles.remove(item); save_control_data(CONTROL_DATA); return jsonify({"ok": True})
            data = request.get_json(silent=True) or {}
            name = str(data.get("name", item["name"])).strip()[:80]
            if not name: return jsonify({"error": "Название не может быть пустым."}), 400
            item["name"] = name; save_control_data(CONTROL_DATA)
            return jsonify({"ok": True, "profile": item})

    @app.route("/api/ui/profiles/<profile_id>/load", methods=["POST"])
    def load_ui_profile(profile_id):
        with CONTROL_DATA_LOCK:
            item = next((p for p in CONTROL_DATA.get("profiles", []) if p.get("id") == profile_id), None)
            if item is None: return jsonify({"error": "Профиль не найден."}), 404
            vector = item.get("state_vector")
            if not isinstance(vector, list) or len(vector) != int(config.get("swarms", {}).get("signal_dim", 128)):
                return jsonify({"error": "Сохранённый вектор профиля имеет неверную размерность."}), 409
            CONTROL_DATA["state_override"] = list(vector)
            save_control_data(CONTROL_DATA)
        saved_steering = item.get("steering", {})
        alpha = float(saved_steering.get("alpha", 0.0))
        steering_cfg = config.setdefault("steering", {})
        for key, default in (("gain", 5.0),):
            steering_cfg[key] = float(saved_steering.get(key, steering_cfg.get(key, default)))
        steering_cfg["alpha"] = alpha
        steering_cfg["enabled"] = bool(saved_steering.get("enabled", alpha > 0)) and alpha > 0
        if qn_core.steering is not None:
            qn_core.steering.alpha = alpha
            qn_core.steering.enabled = bool(steering_cfg["enabled"])
            qn_core.steering.gain = steering_cfg["gain"]
        try:
            tmp = Path("config.json.tmp")
            tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(Path("config.json"))
        except Exception as exc:
            return jsonify({"error": f"Вектор применён, но настройки steering не сохранены: {exc}"}), 500
        return jsonify({"ok": True, "profile": item, "state_override_enabled": True,
                        "steering": {key: steering_cfg[key] for key in ("alpha", "enabled", "gain", "mode")}})

    # ========================================
    # Control Center API: исследовательские темы (не подменяют состояние модели)
    # ========================================
    @app.route("/api/ui/topics", methods=["GET", "POST"])
    @app.route("/api/ui/topics/<topic_id>", methods=["PATCH", "DELETE"])
    def ui_topics_api(topic_id=None):
        with CONTROL_DATA_LOCK:
            topics = CONTROL_DATA.setdefault("topics", [])
            if request.method == "GET": return jsonify({"topics": copy.deepcopy(topics)})
            if request.method == "POST":
                data = request.get_json(silent=True) or {}
                name = str(data.get("name", "")).strip()[:160]
                if not name: return jsonify({"error": "Название темы обязательно."}), 400
                try: pos=float(data.get("position", 0)); conf=float(data.get("confidence", .5)); interest=float(data.get("interest", .5))
                except (TypeError, ValueError): return jsonify({"error": "Позиция и оценки должны быть числами."}), 400
                if not all(np.isfinite(x) for x in (pos, conf, interest)) or not -1 <= pos <= 1 or not 0 <= conf <= 1 or not 0 <= interest <= 1:
                    return jsonify({"error": "Позиция -1…1, уверенность и интерес 0…1."}), 400
                item = {"id": uuid.uuid4().hex[:12], "name": name, "position": pos, "confidence": conf,
                        "interest": interest, "reason": str(data.get("reason", ""))[:1000], "updated_at": datetime.now().isoformat(), "history": []}
                topics.insert(0, item); save_control_data(CONTROL_DATA)
                return jsonify({"ok": True, "topic": item}), 201
            item = next((t for t in topics if t.get("id") == topic_id), None)
            if item is None: return jsonify({"error": "Тема не найдена."}), 404
            if request.method == "DELETE": topics.remove(item); save_control_data(CONTROL_DATA); return jsonify({"ok": True})
            data = request.get_json(silent=True) or {}
            old = {k: item.get(k) for k in ("position", "confidence", "interest", "reason")}
            name = str(data.get("name", item["name"])).strip()[:160]
            try: pos=float(data.get("position", item.get("position", 0))); conf=float(data.get("confidence", item.get("confidence", .5))); interest=float(data.get("interest", item.get("interest", .5)))
            except (TypeError, ValueError): return jsonify({"error": "Позиция и оценки должны быть числами."}), 400
            if not name or not all(np.isfinite(x) for x in (pos, conf, interest)) or not -1 <= pos <= 1 or not 0 <= conf <= 1 or not 0 <= interest <= 1:
                return jsonify({"error": "Проверьте название и диапазоны значений."}), 400
            item.update({"name": name, "position": pos, "confidence": conf, "interest": interest,
                         "reason": str(data.get("reason", item.get("reason", "")))[:1000], "updated_at": datetime.now().isoformat()})
            if any(old.get(k) != item.get(k) for k in old):
                item.setdefault("history", []).insert(0, {"at": item["updated_at"], "before": old,
                    "after": {k: item.get(k) for k in old}, "reason": item.get("reason", "")})
            save_control_data(CONTROL_DATA)
            return jsonify({"ok": True, "topic": item})

    # ========================================
    # Control Center API: persistent notes + real Event Bus events
    # ========================================
    @app.route("/api/ui/notes", methods=["GET", "POST"])
    @app.route("/api/ui/notes/<note_id>", methods=["DELETE"])
    def ui_notes_api(note_id=None):
        with CONTROL_DATA_LOCK:
            notes = CONTROL_DATA.setdefault("notes", [])
            if request.method == "GET": return jsonify({"notes": copy.deepcopy(notes)})
            if request.method == "POST":
                data = request.get_json(silent=True) or {}
                event_text = str(data.get("event", "")).strip()[:2000]
                if not event_text: return jsonify({"error": "Текст записи обязателен."}), 400
                note = {"id": uuid.uuid4().hex[:12], "timestamp": datetime.now().isoformat(),
                        "type": str(data.get("type", "observation"))[:40], "event": event_text,
                        "influence": str(data.get("influence", "Ручная заметка исследователя"))[:500], "level": "info"}
                notes.insert(0, note); save_control_data(CONTROL_DATA)
            else:
                note = next((n for n in notes if n.get("id") == note_id), None)
                if note is None: return jsonify({"error": "Запись не найдена."}), 404
                notes.remove(note); save_control_data(CONTROL_DATA)
                return jsonify({"ok": True})
        # Публикуем событие через общий путь Event Bus: агенты реально
        # обрабатывают memory_update, а State Aggregator обновляет live-вектор.
        try:
            note_event = {
                "type": "memory_update",
                "text": event_text,
                "source": "control_center_note",
                "timestamp": note["timestamp"],
            }
            note_signals, _note_agents = publish_event(note_event)
            aggregator.aggregate(note_signals, source="internal_note", modulation=brain_lab.impulse_dynamics.get_levels(), modulation_gain=float(config.get("vitalis", {}).get("state_modulation_gain", 0.08)))
        except Exception:
            logger.exception("Не удалось опубликовать memory_update для заметки")
        return jsonify({"ok": True, "note": note}), 201

    @app.route("/api/ui/clear-events", methods=["POST"])
    def clear_ui_events():
        data = request.get_json(silent=True) or {}
        if data.get("confirm") is not True:
            return jsonify({"error": "Для очистки передайте confirm=true."}), 400
        with EVENT_BUS_PUBLISH_LOCK:
            event_bus.clear_log()
        return jsonify({"ok": True, "events_remaining": 0})

    # ========================================
    # Control Center API: локальные вкладки/сессии браузера
    # ========================================
    ui_sessions = {}
    ui_sessions_lock = threading.RLock()
    @app.route("/api/ui/sessions", methods=["GET", "POST"])
    def ui_sessions_api():
        now = datetime.now()
        with ui_sessions_lock:
            stale = [sid for sid, item in ui_sessions.items() if (now - item["seen"]).total_seconds() > 25]
            for sid in stale: ui_sessions.pop(sid, None)
            if request.method == "POST":
                data = request.get_json(silent=True) or {}
                sid = str(data.get("id", "")).strip()[:80]
                if not sid: return jsonify({"error": "id сессии обязателен."}), 400
                ui_sessions[sid] = {"id": sid, "seen": now, "last_seen": now.isoformat(), "user_agent": str(data.get("user_agent", ""))[:200]}
            items = [{"id": item["id"], "last_seen": item["last_seen"], "status": "active"} for item in ui_sessions.values()]
            return jsonify({"sessions": items, "active": len(items), "scope": "локальные вкладки браузера, не внешние пользователи"})

    # ========================================
    # Страница мониторинга агентов
    # ========================================
    @app.route("/agents")
    def agents_page():
        return render_template("agents.html")

    # ========================================
    # Страница внутреннего мира QN
    # ========================================
    @app.route("/inner")
    def inner_world():
        return render_template("inner.html")

    @app.route("/api/v6/status")
    def v6_status():
        runtime = getattr(qn_core, "experience", None)
        payload=runtime.status() if runtime else {"enabled": False}
        controller=getattr(qn_core,"steering",None)
        steering_cfg=config.get("steering",{})
        payload["steering"]={"enabled":bool(controller.enabled if controller else False),
            "alpha":float(controller.alpha if controller else steering_cfg.get("alpha",0.0)),
            "mode":"impulse_projection","signal_dim":int(steering_cfg.get("signal_dim",128)),
            "note":"Полный вектор импульса проецируется в logits словаря; вмешательство в hidden state не реализовано."}
        return jsonify(payload)

    @app.route("/api/v6/episodes")
    def v6_episodes():
        runtime = getattr(qn_core, "experience", None)
        return jsonify({"episodes": runtime.recent(request.args.get("limit", 30, type=int)) if runtime else []})

    @app.route("/experience")
    def v6_page():
        return render_template("experience.html")

    return app


# ============================================
# 8. Фоновые задачи (Vitalis heartbeat)
# ============================================
def start_background_tasks(event_bus, config: dict,
                           initiative_engine: InitiativeEngine,
                           monologue_engine: MonologueEngine,
                           aggregator,
                           mood_calculator: MoodCalculator,
                           brain_lab: BrainLab, runtime=None):
    """Advance internal dynamics in background; initiative is state-triggered, not time-triggered."""

    async def timer_tick():
        while True:
            tick_seconds = int(CONTROL_DATA.get("settings", {}).get("tick_interval", 5))
            await asyncio.sleep(max(1, min(60, tick_seconds)))
            event = {"type": "timer_tick", "source": "internal_dynamics", "timestamp": datetime.now().isoformat()}
            try:
                with EVENT_BUS_PUBLISH_LOCK:
                    callbacks = list(event_bus.subscribers)
                    signals = await event_bus.publish(event)
                active_agents = [getattr(callback, "__self__", None) for callback in callbacks]
                previous_state = aggregator.get_current_state()
                state_vector = aggregator.aggregate(signals, source="timer_tick", modulation=brain_lab.impulse_dynamics.get_levels(), modulation_gain=float(config.get("vitalis", {}).get("state_modulation_gain", 0.08)))
                mood = mood_calculator.calculate(state_vector)
                brain_lab.observe_qn_event(event, signals=signals, agents=active_agents, state_vector=state_vector)
                if runtime:
                    runtime.observe("timer_tick", state_vector, brain_lab.impulse_dynamics.get_channel_levels(), mood)
                # The tick updates state only. InitiativeEngine decides from measured
                # state change + signal evidence; the existence of a tick is not a trigger.
                initiative_engine.observe_state(state_vector, signals=signals,
                                                active_agents=active_agents,
                                                source="timer_tick_state_transition",
                                                internal_channels=brain_lab.impulse_dynamics.get_channel_levels())
                delta = float(np.linalg.norm(np.asarray(state_vector) - np.asarray(previous_state)))
                logger.debug("INTERNAL_STATE_UPDATE delta_l2=%.6f state_norm=%.6f mood=%s",
                             delta, float(np.linalg.norm(state_vector)), mood.get("mood", "unknown"))
            except Exception as e:
                logger.exception("Ошибка фонового обновления внутреннего состояния: %s", e)

    def run_loop():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(timer_tick())

    thread = threading.Thread(target=run_loop, daemon=True, name="qn-internal-dynamics")
    thread.start()
    logger.info("Фоновые обновления запущены: timer_tick обновляет состояние; генерация инициативы запускается только при устойчивом значимом изменении состояния")


# ============================================
# 9. Точка входа
# ============================================
def main():
    logger.info("=" * 60)
    logger.info("🧬 QN-EVO V6 — Unified Experience")
    logger.info("=" * 60)

    # 1. Загружаем конфигурацию
    config = load_config()

    # 2. Инициализируем Event Bus
    event_bus = init_event_bus(config)

    # 3. Инициализируем State Aggregator
    aggregator = init_state_aggregator(config)

    # 3.5. Инициализируем QN Core (модель + steering)
    qn_core = QNCore(config)
    runtime = UnifiedSessionRuntime(config) if config.get("experience", {}).get("enabled", True) else None
    qn_core.experience = runtime

    # 4. Регистрируем скрипты-агенты
    agents = register_agents(event_bus, aggregator, config)

    # 4.5. Инициализируем Learning Engine
    learning_engine = LearningEngine(agents)

    # 4.6. Инициализируем Vitalis (настроение + инициатива + монологи)
    signal_dim = config.get("swarms", {}).get("signal_dim", 128)
    mood_calculator = MoodCalculator(signal_dim=signal_dim)
    initiative_engine = InitiativeEngine(agents, qn_core, config, generation_lock=QN_GENERATION_LOCK)
    monologue_engine = MonologueEngine(qn_core, config)
    brain_lab = BrainLab(
        db_path=config.get("brain_lab", {}).get("db_path", "data/brain_lab.sqlite3"),
        target_neurons=config.get("brain_lab", {}).get("target_neurons", 10_000_000),
        neurons_per_population=config.get("brain_lab", {}).get("neurons_per_population", 32),
        max_routes=config.get("brain_lab", {}).get("max_active_routes", 10_000),
        route_interval_s=config.get("brain_lab", {}).get("route_interval_s", 0.5),
    )
    brain_lab.register_agents(agents)
    initiative_engine.brain_lab = brain_lab
    brain_lab.impulse_dynamics.start()
    brain_lab.initiative_thresholds = {
        "score_threshold": initiative_engine.score_threshold,
        "delta_threshold": initiative_engine.delta_threshold,
        "required_persistence": initiative_engine.required_consecutive,
        "min_active_signals": initiative_engine.min_active_signals,
        "cooldown_s": initiative_engine.cooldown,
    }
    initiative_engine.observer = brain_lab.record_initiative

    # 4.7. QN World: отдельная среда с собственным телом, локальным восприятием и полным журналом.
    causal_trace_path = Path(config.get("world", {}).get("causal_trace_path", "logs/qn_causal_trace.jsonl"))
    causal_trace_path.parent.mkdir(parents=True, exist_ok=True)
    causal_trace_lock = threading.Lock()

    def append_causal_trace(payload):
        """Append one compact, replayable record for the world→impulse→state chain."""
        with causal_trace_lock:
            with causal_trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
                f.flush()

    def bridge_world_event(record):
        """Trace world event → Vitalis inputs/levels → StateAggregator output."""
        world_type = str(record.get("type", "event"))
        trace_id = str(record.get("trace_id") or record.get("event_id") or uuid.uuid4())
        payload = record.get("payload", {}) if isinstance(record.get("payload", {}), dict) else {}
        event = {"type": "qn_world_" + world_type,
                 "source": "qn_world", "timestamp": record.get("timestamp"),
                 "world_event_id": record.get("event_id"), "world_tick": record.get("tick"),
                 "trace_id": trace_id, "parent_event_id": record.get("parent_event_id"),
                 "actor_id": record.get("actor_id"), "target_id": record.get("target_id"),
                 "ground_truth": record.get("ground_truth"), "payload": payload}
        try:
            state_at_event_receipt = aggregator.get_current_state()
            impulse_before = brain_lab.impulse_dynamics.get_channel_levels()
            direct_impulse = brain_lab.impulse_dynamics.feed_world_event(
                world_type, payload, source="qn_world", trace_id=trace_id)
            with EVENT_BUS_PUBLISH_LOCK:
                signals = asyncio.run(event_bus.publish(event))
            active_agents = [getattr(callback, "__self__", None) for callback in list(event_bus.subscribers)]
            # Agent-derived inputs are fed before aggregation, so this event can affect
            # the same state transition that is logged below.
            brain_lab.observe_qn_event(event, signals=signals, agents=active_agents, state_vector=None)
            impulse_after = brain_lab.impulse_dynamics.get_channel_levels()
            # Keep the before/aggregate/after snapshot atomic relative to timer_tick updates.
            with aggregator._aggregate_lock:
                state_before_aggregate = aggregator.get_current_state()
                state = aggregator.aggregate(signals, source="qn_world_event", modulation=brain_lab.impulse_dynamics.get_levels(),
                                             modulation_gain=float(config.get("vitalis", {}).get("state_modulation_gain", 0.08)))
                state_after = aggregator.get_current_state()
            delta = np.asarray(state_after, dtype=np.float32) - np.asarray(state_before_aggregate, dtype=np.float32)
            trace = {
                "timestamp": datetime.now(timezone.utc).isoformat(), "stage": "world_to_impulse_to_state",
                "run_id": record.get("run_id"), "trace_id": trace_id,
                "world_event_id": record.get("event_id"), "parent_event_id": record.get("parent_event_id"),
                "world_event_type": world_type, "world_tick": record.get("tick"),
                "actor_id": record.get("actor_id"), "target_id": record.get("target_id"),
                "ground_truth": record.get("ground_truth"),
                "payload_summary": {k: payload.get(k) for k in ("action", "success", "message", "before", "after", "position", "attempted_position", "exit_visible", "body", "nearby_inhabitants", "nearby_terrain", "contact_type", "reason", "selected_action", "override_reason", "observation_tick", "decision_tick", "inference_ms", "ticks_elapsed_during_inference", "state_input_norm", "state_input_hash", "state_input_source", "impulse_levels_at_decision") if k in payload},
                "decision_result_summary": ({k: payload.get("result", {}).get(k) for k in ("action", "success", "message", "action_id", "before", "after", "trace_id") if k in payload.get("result", {})} if isinstance(payload.get("result"), dict) else None),
                "impulse_mapping": direct_impulse,
                "impulse_before_agent_signals": impulse_before, "impulse_after_agent_signals": impulse_after,
                "impulse_delta": {k: float(impulse_after.get(k, 0.0) - impulse_before.get(k, 0.0)) for k in impulse_after},
                "agent_signal_count": len(signals or []),
                "active_agent_count": sum(1 for sig in (signals or []) if sig is not None and float(np.linalg.norm(np.asarray(sig, dtype=np.float32))) > 1e-8),
                "state_at_event_receipt_norm": float(np.linalg.norm(state_at_event_receipt)),
                "state_before_aggregate_norm": float(np.linalg.norm(state_before_aggregate)),
                "state_after_norm": float(np.linalg.norm(state_after)),
                "state_delta_l2": float(np.linalg.norm(delta)),
                "state_delta_max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0,
                "state_changed_dimensions": int(np.count_nonzero(np.abs(delta) > 1e-6)),
                "vitalis_modulation_norm": float(aggregator.last_modulation_norm),
                "initiative_relevance": world_type in {"perception_generated", "wall_collision", "body_hazard_exposure", "qn_action_executed", "inhabitant_assisted", "inhabitant_died", "exit_reached"},
                "decision_evidence": payload if world_type in {"autonomous_decision_completed", "autonomous_decision_failed"} else None,
                "perception_snapshot": payload.get("observation", payload if world_type == "perception_generated" else None),
                "model_output": payload.get("raw_output", payload.get("raw_model_output")) if world_type in {"autonomous_decision_completed", "qn_generation_completed", "qn_decision_parsed"} else None,
                "selected_action": payload.get("model_selected_action", payload.get("action")) if world_type in {"autonomous_decision_completed", "qn_decision_parsed", "qn_action_selected"} else None,
                "executed_action_result": payload.get("result", payload if world_type == "qn_action_executed" else None),
                "prompt": payload.get("prompt") if world_type in {"autonomous_decision_completed", "qn_generation_started"} else None,
                "state_input_vector": payload.get("state_input_vector") if world_type in {"autonomous_decision_completed", "qn_generation_started"} else None
            }
            if runtime:
                perception = payload if world_type == "perception_generated" and not record.get("ground_truth", True) else None
                runtime.observe("world:" + world_type, state_after, impulse_after, perception=perception,
                    episode={"event_type":world_type,"trace_id":trace_id,"event_id":record.get("event_id"),
                        "world_tick":record.get("tick"),"actor_id":record.get("actor_id"),
                        "target_id":record.get("target_id"),"ground_truth":record.get("ground_truth"),
                        "payload":{k:payload.get(k) for k in ("action","success","message","contact_type","reason","need","health_after","stress_after","channel","intensity","position","body","nearby_inhabitants") if k in payload}})
            append_causal_trace(trace)
            brain_lab._record("world_causal_trace", "QNWorldBridge", trace)
        except Exception:
            logger.exception("Не удалось передать событие QN World в рой/causal trace")

    world_engine = QNWorldEngine(qn_core=qn_core, aggregator=aggregator, brain_lab=brain_lab, config=config, generation_lock=QN_GENERATION_LOCK)
    world_engine.causal_trace_path = causal_trace_path
    world_engine.event_sink = bridge_world_event
    logger.info("QN World инициализирован: %sx%s, sensor_radius=%s, autonomous=%s",
                world_engine.width, world_engine.height, world_engine.sensor_radius, world_engine.autonomous)

    # 5. Запускаем фоновые задачи
    start_background_tasks(event_bus, config,
                          initiative_engine, monologue_engine,
                          aggregator, mood_calculator, brain_lab, runtime)

    # 6. Создаём Flask-приложение
    app = create_flask_app(config, event_bus, aggregator, agents, qn_core,
                          learning_engine, mood_calculator,
                          initiative_engine, monologue_engine, brain_lab, world_engine)

    if config.get("world", {}).get("autostart", True):
        world_engine.start(autonomous=config.get("world", {}).get("autonomous", True))

    if runtime:
        def thought_feedback(text):
            event = {"type": "qn_thought", "source": "unified_experience", "text": text, "timestamp": datetime.now().isoformat()}
            with EVENT_BUS_PUBLISH_LOCK:
                callbacks = list(event_bus.subscribers)
                signals = asyncio.run(event_bus.publish(event))
            brain_lab.observe_qn_event(event, signals=signals, agents=[getattr(c, "__self__", None) for c in callbacks])
            state = aggregator.aggregate(signals, source="qn_thought", modulation=brain_lab.impulse_dynamics.get_levels())
            runtime.observe("thought_feedback", state, brain_lab.impulse_dynamics.get_channel_levels())
        runtime.start(qn_core, aggregator, QN_GENERATION_LOCK, thought_feedback)

    # 7. Запускаем сервер
    host = config.get("gui", {}).get("host", "127.0.0.1")
    port = config.get("gui", {}).get("port", 5000)
    debug = config.get("gui", {}).get("debug", False)

    logger.info(f"🌐 Сервер запущен: http://{host}:{port}")
    logger.info("=" * 60)

    try:
        app.run(host=host, port=port, debug=debug, use_reloader=False)
    except KeyboardInterrupt:
        logger.info("🛑 Остановка по запросу пользователя")
    finally:
        if runtime: runtime.stop()
        world_engine.stop()
        brain_lab.impulse_dynamics.stop()
        logger.info("👋 QN-EVO выключена")


if __name__ == "__main__":
    main()
