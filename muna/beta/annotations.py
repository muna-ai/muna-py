# 
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from typing_extensions import deprecated

from ..types import BatchConfig, Parameter

class Annotations:
    """
    Predictor parameter annotations for inference client compatibility.
    """

    @classmethod
    @deprecated("Use `Annotations.SpeechSpeed` instead.")
    def AudioSpeed(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Deprecated: Use `Annotations.SpeechSpeed` instead.
        """
        return cls.SpeechSpeed(
            description=description,
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    @deprecated("Use `Annotations.SpeechVoice` instead.")
    def AudioVoice(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Deprecated: Use `Annotations.SpeechVoice` instead.
        """
        return cls.SpeechVoice(
            description=description,
            **kwargs
        )

    @classmethod
    def ChatMessages(
        cls,
        *,
        description: str,
        context_length: int, # prompt + completion tokens
        batch: BatchConfig | None = None,
        **kwargs
    ) -> Parameter:
        """
        Chat messages parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.messages",
            context_length=context_length,
            batch=batch,
            **kwargs
        )

    @classmethod
    def ChatAudios(
        cls,
        *,
        description: str,
        sample_rate: int,
        **kwargs
    ) -> Parameter:
        """
        Decoded PCM audio referenced by `{"type": "audio"}` content parts,
        in order of appearance across the conversation. All entries share
        the declared `sample_rate`.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.audios",
            sample_rate=sample_rate,
            **kwargs
        )

    @classmethod
    def ChatImages(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Decoded images referenced by chat content parts, in their order
        of appearance across the conversation.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.images",
            **kwargs
        )

    @classmethod
    def ChatTools(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Tool definitions the model may call, as OpenAI function tool
        dictionaries. Rendered into the prompt by the chat template.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.tools",
            **kwargs
        )

    @classmethod
    def EmbeddingTexts(
        cls,
        *,
        description: str,
        context_length: int | None = None,
        batch: BatchConfig | None = None,
        **kwargs
    ) -> Parameter:
        """
        Text embedding inputs. The optional context length is the token limit
        per text, including tokenizer special tokens, enforced by the predictor.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.embeddings.texts",
            context_length=context_length,
            batch=batch,
            **kwargs
        )

    @classmethod
    def EmbeddingImages(
        cls,
        *,
        description: str,
        batch: BatchConfig | None = None,
        **kwargs
    ) -> Parameter:
        """
        Decoded image embedding inputs, in their order within the request.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.embeddings.images",
            batch=batch,
            **kwargs
        )

    @classmethod
    def EmbeddingDims(
        cls,
        *,
        description: str,
        min: int | None = None,
        max: int | None = None,
        **kwargs
    ) -> Parameter:
        """
        Embedding Matryoshka dimensions parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.embeddings.dims",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def FrequencyPenalty(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Frequency penalty parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.frequency_penalty",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def ImagePrompt(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Image editing prompt parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.images.prompt",
            **kwargs
        )

    @classmethod
    def ImageCount(
        cls,
        *,
        description: str,
        min: int | None = None,
        max: int | None = None,
        **kwargs
    ) -> Parameter:
        """
        Image count parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.images.count",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def ImageHeight(
        cls,
        *,
        description: str,
        min: int | None = None,
        max: int | None = None,
        **kwargs
    ) -> Parameter:
        """
        Image height parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.images.height",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def ImageWidth(
        cls,
        *,
        description: str,
        min: int | None = None,
        max: int | None = None,
        **kwargs
    ) -> Parameter:
        """
        Image width parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.images.width",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def MaxOutputTokens(
        cls,
        *,
        description: str,
        min: int | None = None,
        max: int | None = None,
        **kwargs
    ) -> Parameter:
        """
        Maximum output tokens parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.max_output_tokens",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def PresencePenalty(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Presence penalty parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.presence_penalty",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def ReasoningEffort(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Reasoning effort parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.reasoning_effort",
            **kwargs
        )
    
    @classmethod
    def ResponseFormat(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Response format parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.response_format",
            **kwargs
        )

    @classmethod
    @deprecated("Use `Annotations.TopP` instead.")
    def SamplingProbability(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Sampling probability parameter.

        Deprecated: Use `Annotations.TopP` instead.
        """
        return cls.TopP(
            description=description,
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    @deprecated("Use `Annotations.Temperature` instead.")
    def SamplingTemperature(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Sampling temperature parameter.

        Deprecated: Use `Annotations.Temperature` instead.
        """
        return cls.Temperature(
            description=description,
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def Seed(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Sampling seed parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.seed",
            **kwargs
        )

    @classmethod
    def SpeechInstructions(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Instructions to control the voice of generated speedh.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.audio.speech.instructions",
            **kwargs
        )

    @classmethod
    def SpeechPrompt(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Text to synthesize as speech. Opts the predictor into speech generation.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.audio.speech.input",
            **kwargs
        )

    @classmethod
    def SpeechSpeed(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Speech generation speed parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.audio.speech.speed",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def SpeechVoice(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Voice to use when generating speech.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.audio.speech.voice",
            **kwargs
        )

    @classmethod
    def StopSequences(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Stop sequences parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.stop",
            **kwargs
        )

    @classmethod
    def SystemOneQuestions(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        TypeSafe System One questions parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="typesafe.systemone.questions",
            **kwargs
        )

    @classmethod
    def SystemOneState(
        cls,
        *,
        description: str,
        context_length: int, # state + questions tokens
        **kwargs
    ) -> Parameter:
        """
        TypeSafe System One state parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="typesafe.systemone.state",
            context_length=context_length,
            **kwargs
        )

    @classmethod
    def Temperature(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Sampling temperature parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.temperature",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def TopK(
        cls,
        *,
        description: str,
        min: int | None = None,
        max: int | None = None,
        **kwargs
    ) -> Parameter:
        """
        Top-K sampling parameter for the Anthropic messages API.
        """
        return Parameter(
            name="",
            description=description,
            denotation="anthropic.messages.top_k",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def TopP(
        cls,
        *,
        description: str,
        min: float | None = None,
        max: float | None = None,
        **kwargs
    ) -> Parameter:
        """
        Top-P (nucleus) sampling parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.chat.completions.top_p",
            min=min,
            max=max,
            **kwargs
        )

    @classmethod
    def TranscriptionLanguage(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Transcription language parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.audio.transcriptions.language",
            **kwargs
        )

    @classmethod
    def TranscriptionPrompt(
        cls,
        *,
        description: str,
        **kwargs
    ) -> Parameter:
        """
        Transcription prompt parameter.
        """
        return Parameter(
            name="",
            description=description,
            denotation="openai.audio.transcriptions.prompt",
            **kwargs
        )
