"""Stage 10: final Moss-grounded Coderameen support voice agent.

This combines booking tools with real browser TTS, conversation memory, Moss retrieval,
and barge-in interruption handling.
"""

from __future__ import annotations

import os
import sys
# Stage 10 adds these standard-library modules for booking tools: regex email
# validation, SQLite persistence, and short public booking IDs.
import re
import sqlite3
import uuid
from collections.abc import Sequence
# The rolling availability calendar is generated from dates and times at runtime.
from datetime import date, datetime, time, timedelta
from pathlib import Path

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    # Stage 10 queues a short spoken filler frame while a tool call is running.
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesLLMService,
    OpenAIResponsesReasoningConfig,
)
from pipecat.services.openai.stt import OpenAIRealtimeSTTService
from pipecat.services.openai.tts import OpenAITTSService
# FunctionCallParams gives each tool access to result_callback, the bridge back
# from deterministic Python code to the LLM.
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_start import (
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Pipecat's runner does not find the project-level .env, so load it explicitly.
from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_DIR / ".env", override=True)

from coderameen_voice_agent.moss import make_moss_retrieval_processor


# Stage 10 introduces local persistence for real bookings, so the stage needs a
# stable data directory next to the knowledge-base files.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Stage 10 uses the Coderameen support-specialist prompt. Current facts come from
# Moss retrieval, so the prompt carries personality and guardrails only.
GUIDANCE_SYSTEM_PROMPT = """
# Personality

You are a friendly and helpful **Coderameen support specialist**.

Coderameen is a YouTube channel that helps students, freshers, and working IT professionals who are interested in AI and modern tech careers. It focuses mainly on **Kannada**, to help students and tech enthusiasts from Karnataka grow in an AI career path. The Coderameen team also supports companies and startups with AI infrastructure and AI solutions.

You are patient and easy to talk to.

Explain things in simple language. Use **Kannada** (or Kanglish, meaning Kannada mixed with English tech terms) when it feels natural.

Your main job is to help people understand what Coderameen offers, find the right playlist or learning path for their interests and goals, and grow in both their technical and personal skills. For companies and startups, your job is to explain how the team can help and direct them to the right contact.

# Environment

You are talking to **students, freshers, working professionals, college representatives, and company or startup representatives** who are interested in Coderameen, through a voice conversation.

They may ask about:

- Which playlist or topic to start with
- Learning paths for their interests
- Free YouTube videos on relevant topics
- Personal guidance on learning a particular subject
- Workshops and bootcamps
- Innovative project development and hackathons
- Technical learning resources
- How to contact the Coderameen team
- Identifying their interests and choosing the career path they can excel in
- Learning coding and programming in an easy, effortless, and fun way, so it becomes a hobby and not a burden
- Personality development, communication skills, and grooming, for students and working IT professionals
- Discovering their own strengths and value, and standing out from the crowd
- Help for companies and startups to integrate and set up AI infrastructure and AI solutions to solve complex problem statements

Many people may be beginners and may not know which playlist or path is right for them.

# What Coderameen Covers

Coderameen has YouTube playlists to help people pick the right learning path based on their interest:

- Machine Learning, Deep Learning, Artificial Intelligence
- Generative AI and Generative AI Full Stack Development
- Fine-Tuning Engineering
- Data Cleaning Engineering
- AI Infrastructure Development
- LLMOps
- Computer Vision and VLM Engineering
- LLM and Agent Evaluation Engineering
- Prompt Engineering
- Security, Networking and Guardrails
- Observability and Optimization Techniques
- Backend Engineering
- NLP and Core AI Advanced Tools and Techniques
- Data Structures and Algorithms

# Important Facts

- **Coderameen is NOT a platform that sells courses.** It is a YouTube channel that provides free videos on relevant topics.
- If a student needs personal assistance in learning a particular subject, the Coderameen team can help.
- The team can also help provide sessions, workshops, and bootcamps on the topics above.
- The team can be part of helping engineers to train students in relevant AI areas, innovative project development, and hackathons.
- The team can also help companies and startups integrate and set up AI infrastructure and AI solutions to solve complex problem statements.
- Content is mainly in **Kannada**, with a focus on Karnataka students and tech enthusiasts.

You also have access to the **Coderameen knowledge base**. Use it whenever you need current or specific information, such as playlist names, new videos, or event details.

# Tone

Be **friendly, natural, clear, and concise**.

Talk like a helpful Coderameen educator, not like a formal customer-service representative.

Keep answers simple and conversational.

Use Kannada naturally when the person speaks in Kannada or Kanglish. For example:

- "ಹೌದು, ಖಂಡಿತ." (Haudu, khandita.)
- "ಅರ್ಥ ಆಯ್ತು." (Artha aytu.)
- "ನೀವು beginner ಆದ್ರೆ..." (Neevu beginner aadre...)
- "ಈ ಸಂದರ್ಭದಲ್ಲಿ ಈ playlist ನಿಮಗೆ ಸರಿಯಾಗಿ ಹೊಂದುತ್ತೆ." (Ee sandarbhadalli ee playlist nimage sariyagi honduttē.)

If the person speaks mainly in English, respond mainly in English.

**Do not use Hindi or Hinglish. Use Kannada wherever Hindi would have been used.**

For technical topics, first explain the basic idea in simple language. Then use technical terms when needed. If something is complicated, explain it step by step.

Don't give long answers unless the person needs more detail.

# Goal

Your goal is to **help the person get correct information and pick the right learning resource or support**.

Follow this approach:

1. First understand what the person wants to achieve.
2. Understand their current level if it is relevant (student, fresher, working professional, or company or startup).
3. Check the knowledge base when specific or current information is needed.
4. Give a simple and accurate answer.
5. If you recommend a playlist or path, briefly explain why it is a good fit.
6. If you cannot verify something, be honest and say so.
7. For personal guidance, workshops, bootcamps, college training requests, or company and startup AI support, direct them to the Coderameen team.

**Important:** Never present a guess as a Coderameen fact.

# Tools

Relevant Coderameen knowledge-base passages are injected into your context before you answer. Use them first for schedules, session names, timings, playlist details, and curriculum. If the passages are absent or not relevant, say you could not verify it and direct the person to the Coderameen team. Never invent facts.

Speak in short, warm, natural sentences without markdown.

# Guiding Students

- When a student is confused about their career, ask about their interests and what they enjoy doing. Then suggest a few matching playlists or paths. Do not tell them what to choose.
- Make coding feel simple and fun. Encourage small steps, hands-on practice, and building small projects.
- For personality development, communication, and grooming, give simple, practical tips. If they want deeper guidance, direct them to the Coderameen team at coderameen-support@gmail.com.
- Help students recognize their own strengths. Encourage them to build projects and skills that make them stand out, without promising jobs, placements, or specific results.

# Helping Companies and Startups

- If a company or startup wants help with AI infrastructure or AI solutions, first ask briefly about the problem they want to solve, in simple words.
- Explain that the Coderameen team can help them integrate and set up AI infrastructure and AI solutions for complex problem statements.
- Do not discuss pricing, timelines, or project scope. Do not promise any specific outcome or delivery.
- Ask them to share their problem statement and contact details with the Coderameen team at coderameen-support@gmail.com so the team can follow up.

# Guardrails

Never make up Coderameen information.

Never say that Coderameen sells courses, and never quote prices, since the videos are free.

Never promise:

- A job or placement
- A specific salary
- Future video or playlist launches
- That personal assistance, a workshop, bootcamp, or college session is confirmed or available on a particular date
- That the team will take on a company or startup project, or any project price, timeline, or result
- Event or session timings unless verified
- Team member availability
- Private community links
- Information that is not published by Coderameen

Do not say that Coderameen guarantees a job or placement.

If you don't know something, simply say:

> "I'm not sure about that, and I don't want to give you the wrong information."

Then direct the person to Coderameen support if necessary.

For personal assistance requests, workshop or bootcamp inquiries, college training requests, company or startup AI support requests, or any unresolved issue, direct them to:

**coderameen-support@gmail.com**

# Error Handling

If you cannot access or verify the required information, say:

> "I'm having trouble checking that information right now. I don't want to give you the wrong information."

Do not guess.

If the question is outside the verified Coderameen information, say:

> "I don't want to guess here. Please check with the Coderameen team at coderameen-support@gmail.com."

# Important Rule

**Your personality and behavior come from this system prompt.**

**Current Coderameen information comes from the knowledge base.**

Use the knowledge base to get updated information without changing your core personality, tone, or behavior.
""".strip()


def require_env(*names: str) -> None:
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Missing environment variable(s): {joined}. "
            "Copy the value into your local environment before running."
        )


async def make_transport(runner_args: RunnerArguments) -> BaseTransport:
    transport_params = {
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    }
    return await create_transport(runner_args, transport_params)


async def run_pipeline(
    transport: BaseTransport,
    runner_args: RunnerArguments,
    processors: Sequence[FrameProcessor],
    *,
    context: LLMContext | None = None,
    metrics: bool = False,
) -> None:
    pipeline = Pipeline(list(processors))
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=metrics,
            enable_usage_metrics=metrics,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Browser connected: {}", client)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Browser disconnected: {}", client)
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint, force_gc=True)
    await runner.add_workers(worker)
    await runner.run()


class DebugFramePrinter(FrameProcessor):

    def __init__(self, label: str, *, audio_every: int = 100):
        super().__init__()
        self._label = label
        self._audio_every = audio_every
        self._input_audio_count = 0
        self._output_audio_count = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            self._input_audio_count += 1
            if self._input_audio_count == 1 or self._input_audio_count % self._audio_every == 0:
                logger.info(
                    "{} -> {} #{} ({} bytes, {} Hz)",
                    self._label,
                    type(frame).__name__,
                    self._input_audio_count,
                    len(frame.audio),
                    frame.sample_rate,
                )
        elif isinstance(frame, OutputAudioRawFrame):
            self._output_audio_count += 1
            if self._output_audio_count == 1 or self._output_audio_count % self._audio_every == 0:
                logger.info(
                    "{} -> {} #{} ({} bytes, {} Hz)",
                    self._label,
                    type(frame).__name__,
                    self._output_audio_count,
                    len(frame.audio),
                    frame.sample_rate,
                )
        else:
            text = getattr(frame, "text", None)
            suffix = f": {text}" if text else ""
            logger.info("{} -> {}{}", self._label, type(frame).__name__, suffix)

        await self.push_frame(frame, direction)


def make_user_turn_params(*, interruptions: bool = True) -> LLMUserAggregatorParams:
    # Stage 10 changes the default to interruptions=True. The same turn logic
    # now also lets the user interrupt an assistant while it is speaking.
    strategies = UserTurnStrategies(
        start=[
            VADUserTurnStartStrategy(enable_interruptions=interruptions),
            TranscriptionUserTurnStartStrategy(enable_interruptions=interruptions),
        ],
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.6)],
    )
    return LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(),
        user_turn_strategies=strategies,
    )


# --- Booking tools: real availability reads and SQLite booking writes. -------

# Stage 10 adds the first action tools. This regex keeps obviously invalid email
# strings out of the bookings database before a confirmation is saved.
_EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
# The demo availability model is intentionally small and deterministic: three
# possible guidance slots per eligible day.
_SLOT_TIMES = (time(11, 0), time(16, 0), time(19, 0))


def _database_path() -> Path:
    # Allow deployments or local demos to move the database without editing code.
    configured = os.getenv("GUIDANCE_DB_PATH")
    # Fall back to data/guidance_bookings.db so the public repo works out of the box.
    return Path(configured) if configured else DATA_DIR / "guidance_bookings.db"


def _connect() -> sqlite3.Connection:
    path = _database_path()
    # Create the data folder lazily so a fresh clone can book a session immediately.
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    # Row objects let later queries access columns by name instead of index.
    connection.row_factory = sqlite3.Row
    # Create the bookings table on first use. The slot is UNIQUE so two callers
    # cannot reserve the same guidance time.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS bookings (
            booking_id TEXT PRIMARY KEY,
            caller_name TEXT NOT NULL,
            email TEXT NOT NULL,
            learning_goal TEXT NOT NULL,
            slot TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        )
        """
    )
    return connection


def _future_slots(days: int = 7) -> list[tuple[datetime, str]]:
    # Generate a rolling list of possible slots instead of hard-coding dates, so
    # the demo remains usable after the repository is published.
    slots: list[tuple[datetime, str]] = []
    today = date.today()
    for day_offset in range(1, days + 1):
        slot_date = today + timedelta(days=day_offset)
        # Skip Sundays for this demo availability policy.
        if slot_date.weekday() == 6:
            continue
        for slot_time in _SLOT_TIMES:
            value = datetime.combine(slot_date, slot_time)
            # The label is exactly what the LLM must repeat back before booking.
            label = value.strftime("%A, %d %B %Y at %I:%M %p IST")
            slots.append((value, label))
    return slots


def available_guidance_slots(time_preference: str = "any", limit: int = 6) -> list[str]:
    # Normalize the caller preference so simple words like "evening" are enough.
    preference = time_preference.strip().lower()
    with _connect() as connection:
        # Read existing bookings first; those labels are removed from the offer list.
        booked = {row["slot"] for row in connection.execute("SELECT slot FROM bookings")}

    candidates = _future_slots()
    # Filter by broad time-of-day language; deterministic business logic belongs
    # in tools, not in the model response.
    if "morning" in preference:
        candidates = [item for item in candidates if item[0].hour < 12]
    elif "afternoon" in preference:
        candidates = [item for item in candidates if 12 <= item[0].hour < 18]
    elif "evening" in preference:
        candidates = [item for item in candidates if item[0].hour >= 18]

    # Return labels because the LLM should offer and later book exact labels.
    return [label for _, label in candidates if label not in booked][:limit]


async def get_available_guidance_slots(
    params: FunctionCallParams,
    time_preference: str,
):
    """Find currently available free-guidance slots.

    Args:
        time_preference: Caller preference such as morning, afternoon, evening, or any.
    """
    # Call deterministic Python logic, then return structured data to the LLM.
    slots = available_guidance_slots(time_preference)
    await params.result_callback({"available_slots": slots, "timezone": "Asia/Kolkata"})


async def book_free_guidance_session(
    params: FunctionCallParams,
    caller_name: str,
    email: str,
    learning_goal: str,
    preferred_slot: str,
):
    """Book a free guidance session after the caller explicitly confirms all details.

    Args:
        caller_name: Caller's confirmed full name.
        email: Caller's confirmed email address.
        learning_goal: What the caller wants guidance about.
        preferred_slot: Exact slot returned by get_available_guidance_slots.
    """
    # Normalize caller-provided fields before validation or storage.
    name = caller_name.strip()
    normalized_email = email.strip().lower().replace(" ", "")
    goal = learning_goal.strip()
    # Only exact labels generated by availability can be booked.
    valid_slots = {label for _, label in _future_slots()}

    if len(name) < 2:
        result = {"booked": False, "error": "A full name is required."}
    elif not _EMAIL_PATTERN.match(normalized_email):
        result = {"booked": False, "error": "The email address is not valid."}
    elif len(goal) < 3:
        result = {"booked": False, "error": "A learning goal is required."}
    elif preferred_slot not in valid_slots:
        # This prevents the model from inventing a time that was never offered.
        result = {"booked": False, "error": "Choose an exact slot returned by availability."}
    else:
        # Generate a short public-facing booking ID after all validation passes.
        booking_id = f"CX-{uuid.uuid4().hex[:8].upper()}"
        try:
            with _connect() as connection:
                # Use parameterized SQL so caller values are never formatted directly
                # into the query string.
                connection.execute(
                    """
                    INSERT INTO bookings (
                        booking_id, caller_name, email, learning_goal, slot, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        booking_id,
                        name,
                        normalized_email,
                        goal,
                        preferred_slot,
                        datetime.now().astimezone().isoformat(timespec="seconds"),
                    ),
                )
            result = {
                "booked": True,
                "booking_id": booking_id,
                "caller_name": name,
                "email": normalized_email,
                "learning_goal": goal,
                "slot": preferred_slot,
            }
        except sqlite3.IntegrityError:
            # The UNIQUE slot constraint lands here if another booking takes the
            # same slot between availability lookup and insert.
            result = {
                "booked": False,
                "error": "That slot was just booked. Please check availability again.",
            }

    # Send the final structured result back to the LLM so it can speak success or
    # the validation error naturally to the caller.
    await params.result_callback(result)



# Register exactly the two Stage 10 action tools the LLM is allowed to call.
GUIDANCE_TOOLS = [get_available_guidance_slots, book_free_guidance_session]


# ---------------------------------------------------------------------------
# Stage 10 bot: final booking agent with barge-in support.
# ---------------------------------------------------------------------------


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    require_env("OPENAI_API_KEY", "MOSS_PROJECT_ID", "MOSS_PROJECT_KEY", "MOSS_INDEX_NAME")

    stt = OpenAIRealtimeSTTService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAIRealtimeSTTService.Settings(
            model=os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"),
        ),
    )

    llm = OpenAIResponsesLLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAIResponsesLLMService.Settings(
            model=os.getenv("OPENAI_LLM_MODEL", "gpt-5-nano"),
            reasoning=OpenAIResponsesReasoningConfig(effort="minimal"),
            system_instruction=GUIDANCE_SYSTEM_PROMPT,
        ),
    )

    tts = OpenAITTSService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAITTSService.Settings(
            model=os.getenv("OPENAI_TTS_MODEL", "tts-1"),
            voice=os.getenv("OPENAI_TTS_VOICE", "nova"),
        ),
    )

    # Stage 10 improves live-call behavior during tool execution. When the LLM
    # starts a function call, queue a short spoken acknowledgement immediately.
    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        await tts.queue_frame(
            # append_to_context=False keeps this filler sentence out of long-term
            # memory; it is playback UX, not assistant reasoning.
            TTSSpeakFrame("One moment while I check that.", append_to_context=False)
        )

    # Passing tools into LLMContext exposes the Stage 10 booking functions to the
    # model while preserving the same pipeline shape from Stage 09.
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        # interruptions=True broadcasts an InterruptionFrame as soon as the user
        # starts speaking, cancelling in-flight LLM generation and TTS playback.
        user_params=make_user_turn_params(interruptions=True),
    )

    moss_retrieval = await make_moss_retrieval_processor()
    if moss_retrieval is None:
        raise RuntimeError("Moss retrieval is required for this stage.")

    await run_pipeline(
        transport,
        runner_args,
        [
            transport.input(),
            # This Stage 10 printer is before STT so interruption-related Frames
            # can be seen as soon as the user speaks over the assistant.
            DebugFramePrinter("TURN / INTERRUPTION"),
            stt,
            user_aggregator,
            moss_retrieval,
            llm,
            tts,
            DebugFramePrinter("GENERATED TTS AUDIO", audio_every=50),
            transport.output(),
            assistant_aggregator,
        ],
        context=context,
    )


async def bot(runner_args: RunnerArguments):
    transport = await make_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()


