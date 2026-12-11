"""Wires all components together once at startup (a tiny dependency container)."""

from __future__ import annotations

from dataclasses import dataclass

from .agent.conversation import AgentService
from .config import Settings
from .evaluation.engine import EvaluationEngine, GatewayJudge
from .models.chaos import ChaosAdapter
from .models.gateway import ModelGateway
from .models.ollama import OllamaAdapter
from .observability.tracing import Tracer
from .prompts import PromptManager
from .rag.pipeline import RAGService
from .services.offline import OfflineRunner
from .services.online_eval import OnlineEvaluator
from .services.playground import PlaygroundService
from .storage import Store


@dataclass
class AppState:
    settings: Settings
    store: Store
    tracer: Tracer
    adapter: ChaosAdapter
    gateway: ModelGateway
    prompts: PromptManager
    engine: EvaluationEngine
    online: OnlineEvaluator
    playground: PlaygroundService
    offline: OfflineRunner
    rag: RAGService
    agent: AgentService


def build_state(s: Settings) -> AppState:
    store = Store(s.db_path)
    tracer = Tracer(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        base_url=s.langfuse_base_url,
        public_url=s.langfuse_public_url,
        environment=s.langfuse_environment,
        release="ai-eval-lab",
    )
    # ChaosAdapter is a pass-through unless a fault is switched on (Phase 13).
    adapter = ChaosAdapter(OllamaAdapter(s.ollama_base_url, s.ollama_timeout_seconds, s.ollama_max_retries))
    gateway = ModelGateway(adapter, tracer, s.pricing_file, s.max_concurrent_model_calls)
    prompts = PromptManager(tracer)
    engine = EvaluationEngine(GatewayJudge(gateway, s.evaluator_model), s.eval_thresholds, tracer)
    online = OnlineEvaluator(engine, store, tracer, sample_rate=s.online_eval_sample_rate, workers=s.online_eval_workers, queue_size=s.online_eval_queue_size)
    return AppState(
        settings=s,
        store=store,
        tracer=tracer,
        adapter=adapter,
        gateway=gateway,
        prompts=prompts,
        engine=engine,
        online=online,
        playground=PlaygroundService(s, gateway, tracer, prompts, engine, online, store),
        offline=OfflineRunner(s, adapter, gateway, engine, tracer, prompts, store),
        rag=RAGService(s, adapter, gateway, tracer, prompts, engine, store),
        agent=AgentService(s, gateway, tracer, prompts, engine, store),
    )
