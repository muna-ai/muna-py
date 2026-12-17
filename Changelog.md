## 0.1.46
+ Added `display_name` argument in `@compile` decorator to specify a marketing name for a given model or function.
+ Added `Predictor.display_name` field to retrieve the marketing name of a given model or function.
+ Added `Parameter.content_type` field to specify the content type of a given parameter.

## 0.1.45
+ Added `extra_body` to OpenAI and Anthropic beta prediction clients.
+ Fixed `muna.beta.openai.images.create` method executing the model twice.

## 0.1.44
+ Added `beta.Annotations.SpeechInstructions` annotation method to specify voice generation options in speech models.

## 0.1.43
+ Added `beta.Annotations.SpeechPrompt` annotation method to explicitly identify text to synthesize as speech.
+ Refactored `beta.Annotations.AudioVoice` annotation method to `SpeechVoice`.
+ Refactored `beta.Annotations.AudioSpeed` annotation method to `SpeechSpeed`.
+ Speech adapters now require an explicit `SpeechPrompt` instead of an unannotated text input.

## 0.1.42
+ Added `beta.Annotations.EmbeddingTexts` annotation method for text embedding inputs in OpenAI-compatible embedding client.
+ Added `beta.Annotations.EmbeddingImages` annotation method for image embedding inputs in OpenAI-compatible embedding client.
+ Added support for base64 image data URIs in `muna.beta.openai.embeddings.create` method.
+ Updated embedding adapters to require explicit embedding input annotations. Embedding models with unannotated inputs will be rejected.

## 0.1.41
+ Minor updates.

## 0.1.40
+ Fixed `ValueError` when creating a remote prediction with a binary return value.
+ Upgraded Function to 0.0.53.

## 0.1.39
+ Minor updates.

## 0.1.38
+ Added `beta.openai.images.edit` method for editing an image with a prompt with image editing models.
+ Added `beta.Annotations.ImagePrompt` annotation method for string parameters that guide image editing.
+ Added `Parameter.Model3D` annotation method for 3D model parameters.

## 0.1.37
+ Added `muna deployments list` CLI command to list your deployments.
+ Added `muna deployments delete` CLI command to delete a deployment.
+ Added `muna.beta.deployments.retrieve` method to retrieve a deployment.
+ Added `muna.beta.deployments.list` method to list your deployments.
+ Added `muna.beta.deployments.delete` method to delete a deployment.
+ Updated `muna compile` CLI command to show live compile progress for each target after code generation.
+ Updated `muna deploy` CLI command to deploy onto Muna hosted compute.
+ Renamed `muna reteieve` CLI command to `muna predictors retrieve`.
+ Renamed `muna archive` CLI command to `muna predictors archive`.
+ Renamed `muna delete` CLI command to `muna predictors delete`.
+ Removed `--overwrite` option from `muna compile` CLI command.
+ Removed deploying to third party inference services.

## 0.1.36
+ Minor updates.

## 0.1.35
+ Added `compute_architecture` parameter to `muna.predictions.create` method for overriding the detected compute architecture (e.g. `sm_100`, `gfx942`, `metal4`).
+ Renamed `client_id` parameter in `muna.predictions.create` method to `target`.
+ Removed `PredictionRequirements.gpu_architecture` field. The compute architecture is now requested by the client instead of reported by the predictor.
+ Removed `--gpu-count` option from `muna deploy` CLI command. The GPU count now comes from the predictor's requirements for the selected GPU.
+ Removed `beta.CompileConstant.meta` field.
+ Updated Function to 0.0.51.

## 0.1.34
+ Added `PredictionResource.size` field for the resource size in bytes.
+ Added `beta.openai.models.retrieve` method for retrieving an OpenAI `Model` object for a predictor.
+ Added `beta.anthropic.models.retrieve` method for retrieving an Anthropic `ModelInfo` object, with limits and capabilities derived from the predictor signature.
+ Removed `PredictionRequirements.disk_bytes` field. Sum `PredictionResource.size` over the prediction's resources instead.
+ Removed fetching of remote image URLs in `muna.beta.openai.chat.completions.create`. Image content parts must now be base64 `data:` URLs.

## 0.1.33
+ Added `Device` type for specifying local compute devices.
+ Added `devices` parameter to `muna.predictions.create` and `muna.predictions.stream` methods.
+ Added `PredictionRequirements` type and `Prediction.requirements` field describing the hardware a compiled model needs.
+ Removed `device` parameter from `muna.predictions.create` and `muna.predictions.stream` methods. Use `devices` instead.

## 0.1.32
+ Added support for running compiled models from Hugging Face repositories with `hf:<repo-id>` tags.

## 0.1.31
+ Added `muna.beta.typesafe.system_one` method for evaluating a state against typed questions with System One decision models.
+ Added `beta.Annotations.SystemOneState` annotation for denoting the state parameter of a decision model.
+ Added `beta.Annotations.SystemOneQuestions` annotation for denoting the questions parameter of a decision model.
+ Upgraded to Function C 0.0.50.

## 0.1.30
+ Added `beta.Annotations.ChatMessages` parameter for denoting a chat conversation input along with the model's context length.
+ Added `Parameter.context_length` field for inspecting the maximum context length in tokens of a chat message parameter.

## 0.1.29
+ Added request validation in the OpenAI- and Anthropic-compatible clients.
+ Added `beta.Annotations.Seed` annotation for denoting a sampling seed parameter.
+ Added `seed` parameter in `beta.openai.chat.completions.create` method.
+ Added `none` reasoning effort in the OpenAI-compatible client for disabling reasoning.
+ Fixed assistant messages with `None` content being passed to predictors without a `content` field; they now receive `""`.

## 0.1.28
+ Added `beta.openai.ChatCompletion.Message` type for the message returned in a chat completion choice.
+ Refactored `beta.openai.Message` into a `TypedDict` so chat predictors pass conversations straight to the chat template.

## 0.1.27
+ Added support for tool calling in the OpenAI-compatible client.
+ Added support for content parts in the OpenAI-compatible client.
+ Added `beta.Annotations.ChatTools` annotation for denoting a tools list parameter that receives OpenAI function tool definitions.
+ Added `beta.Annotations.ChatImages` annotation for denoting an image list parameter that receives decoded image content parts.
+ Added `beta.Annotations.ChatAudios` annotation for denoting an audio list parameter that receives decoded audio content parts.
+ Refactored the Anthropic-compatible client into a pure adapter over the OpenAI chat completions contract. Chat predictors must yield `ChatCompletionChunk` outputs.
+ Removed `featured` parameter in `@muna.compile` decorator.
+ Removed `license` parameter in `@muna.compile` decorator.

## 0.1.26
+ Minor updates.

## 0.1.25
+ Added `muna.beta.anthropic.messages.create` method for creating messages with our Anthropic-compatible client.
+ Added `muna.beta.anthropic.messages.stream` method for streaming messages with our Anthropic-compatible client.
+ Added `beta.Annotations.Temperature` annotation for denoting a sampling temperature parameter.
+ Added `beta.Annotations.TopP` annotation for denoting a top-p (nucleus) sampling parameter.
+ Added `beta.Annotations.TopK` annotation for denoting a top-k sampling parameter in the Anthropic messages API.
+ Added `beta.Annotations.StopSequences` annotation for denoting a stop sequences parameter in the Anthropic messages API.
+ Refactored OpenAI-compatible client to require that chat predictors yield `ChatCompletionChunk` outputs. Predictors that return a full `ChatCompletion` are no longer supported.
+ Deprecated `beta.Annotations.SamplingTemperature` annotation. Use `beta.Annotations.Temperature` annotation instead.
+ Deprecated `beta.Annotations.SamplingProbability` annotation. Use `beta.Annotations.TopP` annotation instead.
+ Removed `TorchToSGLangInferenceMetadata.enable_decode_graphs` field.
+ Removed `TorchToSGLangInferenceMetadata.enable_prefill_graphs` field.

## 0.1.24
+ Added `Message.reasoning_content` field in the OpenAI-compatible client, following the DeepSeek convention for reasoning models.
+ Added `DeltaMessage.reasoning_content` field in the OpenAI-compatible client for streaming reasoning deltas.
+ Added `Usage.completion_tokens_details` field in the OpenAI-compatible client for tracking reasoning tokens.
+ Fixed streaming chat completion accumulation crashing on deltas with no `content` (e.g. reasoning-only deltas).

## 0.1.23
+ Minor updates.

## 0.1.22
+ Fixed deployments created with `muna deploy` crashing due to outdated libraries.

## 0.1.21
+ Fixed `Usage.prompt_tokens_details` field being required when parsing OpenAI compatible responses, causing streaming chat completions to fail on models that do not report it.

## 0.1.20
+ Minor updates.

## 0.1.19
+ Added `beta.KVRoutingMetadata` metadata type to compile an LLM inference function to support KV cache-aware routing.
+ Added `Usage.prompt_tokens_details` field in OpenAI compatible client for tracking cached tokens.
+ Fixed `muna.beta.openai.images.generate` method raising exception when no output format is provided.
+ Refactored `muna.beta.openai.images.create` method to `generate`, matching the official OpenAI client.

## 0.1.18
+ Fixed `muna.beta.openai.images.create` method failing on compiled image generation models that accept a list of prompts.
+ Removed `Predictor.card` field.
+ Removed `Predictor.license` field.
+ Removed `Predictor.media` field.

## 0.1.17
+ Upgraded to Function C 0.0.48.

## 0.1.16
+ Added `muna deploy --provider baremetal` CLI command to deploy compiled functions onto existing nodes via SSH.

## 0.1.15
+ Minor updates.

## 0.1.14
+ Added `beta.DiffusersToSGLangInferenceMetadata` metadata type to compile `diffusers` image generation pipelines for inference with SGLang.
+ Removed `beta.TorchTovLLMInferenceMetadata` metadata type.

## 0.1.13
+ Fixed authentication error when making predictions on deployed models.

## 0.1.12
+ Minor updates.

## 0.1.11
+ Added weight caching in `muna deploy --provider modal` command.

## 0.1.10
+ Added experimental `muna deploy` CLI command to deploy compiled functions onto third-party clouds.

## 0.1.9
+ Added `TorchToSGLangInferenceMetadata.compute_architecture` field to specify compute architecture to compile SGLang engine against.
+ Added `TorchToSGLangInferenceMetadata.tensor_parallelism` field to specify tensor parallelism for SGLang engine.

## 0.1.8
+ Added `LiteRTInterpreterMetadata.options` for modifying runtime LiteRT configuration.
+ Fixed predictions with empty lists being interpreted as array list.

## 0.1.7
+ Minor stability improvements.

## 0.1.6
+ Improved prediction resource download speeds.

## 0.1.5
+ Removed `beta.DFlashSpeculativeDecoding` type. Use `SpeculativeDecodingConfig` type instead.
+ Removed `beta.Eagle3SpeculativeDecoding` type. Use `SpeculativeDecodingConfig` type instead.

## 0.1.4
+ Minor updates.

## 0.1.3
+ Added `beta.TorchToCoreMLInferenceMetadata.compute_precision` field for specifying compute precision when compiling PyTorch models to CoreML.
+ Added `beta.OnnxRuntimeToCoreMLInferenceMetadata.compute_precision` field for specifying compute precision when compiling ONNX models to CoreML.
+ Removed `optimum` exporter support in `OnnxRuntimeInferenceMetadata` metadata type.

## 0.1.2
+ Added support for overriding Muna resource cache directory with `MUNA_CACHE_DIR` environment variable.

## 0.1.1
+ Added `beta.OnnxToCoreMLInferenceMetadata` metadata type to compile ONNXRuntime `InferenceSession` instances for inference on Apple Silicon with CoreML.
+ Refactored `beta.vLLMInferenceMetadata` metadata type to `beta.TorchTovLLMInferenceMetadata`.
+ Removed `muna.beta.TensorRTLLMInferenceMetadata` metadata type.
+ Removed `muna.beta.KVCacheConfig` metadata type.

## 0.1.0
+ Added `beta.DFlashSpeculativeDecoding` type for configuring DFlash speculative decoding for LLM inference.
+ Added `beta.Eagle3SpeculativeDecoding` type for configuring DFlash speculative decoding for LLM inference.
+ Added `beta.SGLangInferenceMetadata.speculative_decoding` parameter for specifying speculative decoding models for accelerated LLM inference.
+ Added `beta.SGLangInferenceMetadata.max_running_requests` parameter for configuring SGLang engine concurrency.
+ Added `beta.SGLangInferenceMetadata.max_total_tokens` parameter for configuring SGLang engine KV cache size.
+ Updated `BatchConfig.capacity` parameter to be optional for `continuous` batching.

## 0.0.104
+ Added `beta.CompileResource.from_hf_hub` method for defining compile resources from Huggingface Hub repositories.

## 0.0.103
+ Removed `beta.IREEInferenceMetadata` metadata type as IREE's performance has been inadequate.

## 0.0.102
+ Removed `beta.TensorRTInferenceMetadata.hardware_compatibility` field.
+ Removed `beta.TensorRTInferenceSessionMetadata.hardware_compatibility` field.
+ Removed `beta.TensorRTHardwareCompatibility` literal type.

## 0.0.101
+ Added `beta.SGLangInferenceMetadata` metadata type to compile large language models for inference with SGLang.
+ Added `beta.vLLMInferenceMetadata` metadata type to compile large language models for inference with vLLM.
+ Added `Parameter.Video` annotation method to specify video input or output parameters for generative media models.
+ Added `BatchConfig.mode` to specify that a parameter supports static, dynamic, or continuous batching.
+ Refactored `BatchConfig.max_count` field to `capacity`.

## 0.0.100
+ Added `beta.TensorRTLLMInferenceMetadata` metadata type to compile large language models for inference in Nvidia AI factories with TensorRT-LLM.
+ Removed `muna transpile` CLI command. Use `muna compile` command instead.
+ Removed `muna.beta.TensorRTInferenceMetadata.precision` field. The compiler will always use explicit precision defined by the model.
+ Removed `muna.beta.TensorRTRTXInferenceMetadata.precision` field. The compiler will always use explicit precision defined by the model.
+ Removed `muna.beta.TensorRTPrecision` literal type.

## 0.0.99
+ Added support for remote and adaptive `acceleration` in `muna.preditions.create` method.
+ Added `muna.beta.KVCacheConfig` for specifying how to compile autoregressive models with KV caching.
+ Removed `muna.beta.predictions.remote.create` method. Use `muna.predictions.create` method instead.
+ Removed `muna.beta.predictions.remote.stream` method. Use `muna.predictions.stream` method instead.
+ Removed `muna.beta.RemoteAcceleration` type. Use `muna.Acceleration` type instead.

## 0.0.98
+ Minor stability improvements.

## 0.0.97
+ Added support for batched transcription models in `openai.audio.transcriptions.create` method.
+ Fixed bug where array list and image list values are empty when making predictions.

## 0.0.96
+ Added support for making predictions with `list[ndarray]` lists of tensors.
+ Added support for making predictions with `complex` numbers.
+ Removed `openvino` as a valid provider in `beta.OnnxRuntimeInferenceMetadata.providers` field.
+ Removed `xnnpack` as a valid provider in `beta.OnnxRuntimeInferenceMetadata.providers` field.
+ Upgraded to Function C 0.0.43.

## 0.0.95
+ Added `BatchConfig` type and `Parameter.batch` field to specify inference batching configuration for parameters.

## 0.0.94
+ Added `muna.beta.openai.images.create` method for using image generation models via our OpenAI-compatible client.
+ Added `beta.Annotations.ImageWidth` annotation method to specify image generation width parameters.
+ Added `beta.Annotations.ImageHeight` annotation method to specify image generation height parameters.
+ Added `beta.Annotations.ImageCount` annotation method to specify image generation count parameters.
+ Added support for `fp16` quantization when using Hexagon Tensor Processor backend with `beta.QnnInferenceMetadata`.
+ Added `beta.QnnInferenceMetadata.quantization_samples` field for specifying quantization calibration data when targeting Hexagon Tensor Processor.

## 0.0.93
+ Added `muna.beta.openai.audio.transcriptions.create` method for using speech-to-text models via our OpenAI-compatible client.
+ Added `beta.TensorRTInferenceSessionMetadata` metadata type to compile ONNXRuntime `InferenceSession` instances for inference on Nvidia GPUs with TensorRT.

## 0.0.92
+ Added `beta.MLXInferenceMetadata` metadata type to compile PyTorch models for inference with MLX on Apple Silicon.
+ Added `beta.MLXInferenceSessionMetadata` metadata type to compile ONNXRuntime `InferenceSession` instances for inference with MLX on Apple Silicon.
+ Added `beta.Audio` type for creating transcriptions on raw PCM audio buffers.
+ Removed `beta.OnnxInferenceMetadata.output_keys` field for specifying model output dictionary keys.

## 0.0.91
+ Fixed sporadic memory corruption when creating predictions with image inputs on Windows.
+ Updated OpenAI client to default to local inference.

## 0.0.90
+ Added `optimum` exporter in `OnnxRuntimeInferenceMetadata` to export LLMs using 🤗 Optimum.

## 0.0.89
+ Added `OnnxRuntimeInferenceSessionMetadata.external_data_path` field for specifying the path to external data files.
+ Added `OnnxRuntimeInferenceSessionMetadata.providers` field for specifying enabled ONNXRuntime providers.
+ Added `OnnxRuntimeInferenceMetadata.providers` field for specifying enabled ONNXRuntime providers.
+ Removed `muna source` CLI command.

## 0.0.88
+ Added `Parameter.SegmentationMap` annotation method to specify segmentation maps.

## 0.0.87
+ Added support for `mp3` respose format in `muna.beta.openai.audio.speech.create` method.
+ Added `min` and `max` arguments in `Annotations.MaxOutputTokens` annotation method.
+ Replaced `Parameter.range` field to `Parameter.min` and `Parameter.max` fields.
+ Upgraded to Function C 0.0.41.

## 0.0.86
+ Added `muna transpile --install-deps` flag to install dependencies before transpiling.

## 0.0.85
+ Added support for providing GitHub file URLs in `muna transpile` CLI command.

## 0.0.84
+ Minor CLI improvements.

## 0.0.83
+ Added `muna transpile` CLI command to transpile Python functions to C++.

## 0.0.82
+ Minor fixes.

## 0.0.81
+ Refactored `Parameter.type` field to `Parameter.dtype`.
+ Refactored `RemoteValue.type` field to `RemoteValue.dtype`.

## 0.0.80
+ Minor stability improvement.

## 0.0.79
+ Updated `@compile` decorator to make `tag` argument optional.
+ Updated `@compile` decorator to make `description` argument optional.

## 0.0.78
+ Fixed errors when creating predictions with certain predictors.

## 0.0.77
+ Fixed errors when compiling predictors with the Muna CLI.

## 0.0.76
+ Minor stability improvements.

## 0.0.75
+ Added `muna.beta.predictions.remote.stream` method to stream remote predictions.
+ Added support for `aac`, `flac`, `opus`, `wav` response formats in `muna.beta.openai.audio.speech.create` function.
+ Fixed `TypeError` when creating a prediction with read-only `bytes` input value.
+ Fixed `AttributeError` when creating a prediction that outputs a binary output value.
+ Removed `Dtype.audio` enumeration member.
+ Removed `Dtype.video` enumeration member.
+ Removed `Dtype.model` enumeration member.

## 0.0.74
+ Fixed `MunaAPIError` exception class raising exception when being unpickled.
+ Refactored `Acceleration` constants to use a `local_` prefix.
+ Removed `beta.openai.Annotations.ResponseStreaming` annotation method.

## 0.0.73
+ Added `beta.LlamaCppInferenceMetadata` class to compile Llama.cpp models for LLM inference.

## 0.0.72
+ Fixed `muna compile` CLI command raising exceptions.
+ Removed `ParameterDenotation` type.

## 0.0.71
+ Added `beta.openai.Annotations.FrequencyPenalty` annotation method to specify LLM frequency penalty parameters.
+ Added `beta.openai.Annotations.MaxOutputTokens` annotation method to specify LLM maximum output token parameters.
+ Added `beta.openai.Annotations.PresencePenalty` annotation method to specify LLM presence penalty parameters.
+ Added `beta.openai.Annotations.ReasoningEffort` annotation method to specify LLM reasoning effort parameters.
+ Added `beta.openai.Annotations.ResponseFormat` annotation method to specify LLM response format parameters.
+ Added `beta.openai.Annotations.ResponseStreaming` annotation method to specify LLM response streaming parameters.
+ Added `beta.openai.Annotations.SamplingProbability` annotation method to specify LLM sampling probability parameters.
+ Refactored `Parameter.AudioSpeed` annotation method to `beta.openai.Annotations.AudioSpeed`.
+ Refactored `Parameter.AudioVoice` annotation method to `beta.openai.Annotations.AudioVoice`.
+ Refactored `Parameter.EmbeddingDims` annotation method to `beta.openai.Annotations.EmbeddingDims`.
+ Refactored `Parameter.SamplingTemperature` annotation method to `beta.openai.Annotations.SamplingTemperature`.
+ Refactored `Parameter.TranscriptionLanguage` annotation method to `beta.openai.Annotations.TranscriptionLanguage`.
+ Refactored `Parameter.TranscriptionPrompt` annotation method to `beta.openai.Annotations.TranscriptionPrompt`.

## 0.0.70
+ Added `muna.beta.openai.audio.speech.create` method for using text-to-speech predictors via the OpenAI API.
+ Added `beta.TensorRTInferenceMetadata.hardware_compatibility` field for specifying TensorRT engine compatibility.
+ Added `Parameter.TranscriptionLanguage` annotation method to specify transcription language input parameters in audio transcription predictors.
+ Added `Parameter.TranscriptionPrompt` annotation method to specify transcription prompt input parameters in audio transcription predictors.
+ Added `Parameter.SamplingTemperature` annotation method to specify sampling temperature input parameter in predictors.

## 0.0.69
+ Added `beta.TensorRTRTXInferenceMetadata` class to compile PyTorch models for inference on Nvidia RTX GPUs with TensorRT-RTX.
+ Fixed errors when creating remote predictions with `muna.beta.predictions.remote.create`.

## 0.0.68
+ Added `beta.RemoteValue` class for working with remote values.
+ Added `beta.OnnxRuntimeInferenceMetadata.optimization` field for optimizing exported ONNX model.
+ Refactored `beta.LiteRTInterpreterMetadata` to `beta.TFLiteInterpreterMetadata`.

## 0.0.67
+ Added `beta.LiteRTInterpreterMetadata` class to compile TensorFlow Lite `Interpreter` instances for inference.
+ Added support for specifying JSON list and dictionary arguments in `muna predict` CLI command.

## 0.0.66
+ Added `beta.CoreMLInferenceSession.exporter` field to support TorchScript and Dynamo CoreML export from PyTorch.
+ Added `beta.OnnxRuntimeInferenceSession.exporter` field to support TorchScript and Dynamo ONNX export from PyTorch.

## 0.0.65
+ Fixed `Parameter` annotations throwing Pydantic errors when used.

## 0.0.64
+ Added `Parameter.DepthMap` annotation method to specify depth map parameters in depth estimation predictors.
+ Fixed `muna.beta.openai.embeddings.create` throwing error due to unhashable type.

## 0.0.63
+ Added `muna.beta.openai.embeddings.create` method for using text embedding predictors via the OpenAI API.
+ Added `input_shapes` in inference metadata types to support compiling PyTorch models with dynamic input shapes.
+ Added `Parameter.EmbeddingDims` annotation method to specify embedding Matryoshka dimension parameters in embedding predictors.
+ Added `Parameter.AudioSpeed` annotation method to specify audio speed parameters in audio generation predictors.
+ Added `Parameter.AudioVoice` annotation method to specify audio voice parameters in audio generation predictors.
+ Added `Parameter.BoundingBox` annotation method to specify bounding box parameters in object detection predictors.
+ Refactored `Parameter.modality` field to `Parameter.denotation`.
+ Renamed `muna --learn` CLI option to `muna --docs`.

## 0.0.62
+ Fix `Muna` constructor failing with error.
+ Removed `@muna.beta.predict` decorator.

## 0.0.61
+ Added `Dtype.bfloat16` data type.

## 0.0.60
+ Added `Parameter.modality` field to specify the modality of a given function parameter.
+ Added `Parameter.sample_rate` field to specify the audio sample rate of audio input or output data.
+ Added `Parameter.Numeric` annotation method to specify numeric input or return types.
+ Added `Parameter.Audio` annotation method to specify audio input or return types.
+ Added `Parameter.Embedding` annotation method to specify embedding input or return types.
+ Added `Parameter.Generic` annotation method to specify generic input or return types.

## 0.0.59
+ Added `muna.Sandbox.run_commands` function to run shell commands when setting up the compiler sandbox.
+ Updated `muna.Sandbox.upload_file` function to require a `to_path` destination in the compiler sandbox.
+ Updated `muna.Sandbox.upload_directory` function to require a `to_path` destination in the compiler sandbox.
+ Fixed CLI prediction inputs with hyphen characters not being parsed correctly.

## 0.0.58
+ Added `beta.IREEInferenceMetadata` class to compile PyTorch models for inference with [IREE](https://iree.dev/).
+ Added `beta.ExecuTorchInferenceMetadata.backend` field for specifying [ExecuTorch backend](https://docs.pytorch.org/executorch/stable/backends-overview.html).
+ Upgraded to Function C 0.0.37.

## 0.0.57
+ Fixed CLI error caused by missing `mcp` dependency.
+ Muna now requires Python 3.11+.

## 0.0.56
+ Added `beta.ExecuTorchInferenceMetadata` class to compile PyTorch models for inference with [ExecuTorch](https://docs.pytorch.org/executorch/stable/index.html).
+ Refactored `beta.RemoteAcceleration` constants to use a `remote_` prefix.
+ Removed `beta.LlamaCppInferenceMetadata` metadata type as it is no longer needed.
+ Removed `beta.ONNXInferenceMetadata` metadata type. Use `beta.OnnxInferenceMetadata` instead.
+ Removed `beta.ONNXRuntimeInferenceSessionMetadata` metadata type. Use `beta.OnnxRuntimeInferenceSessionMetadata` instead.

## 0.0.55
+ Added `beta.TensorRTInferenceMetadata` class to compile PyTorch models for inference on Nvidia GPUs with TensorRT.
+ Added `beta.OnnxInferenceMetadata.output_keys` field for specifying model output dictionary keys.
+ Added `fxn.predictions.delete` method to unload an active predictor from memory.
+ Fixed `fxn.predictions.create` method failing on Windows due to downloaded resources being used by more than one process.

## 0.0.54
+ Added support for targeting `htp` inference backend in `beta.QnnInferenceMetadata`.
+ Added `index_url` argument in `Sandbox.pip_install(...)` method to specify Python package index URL.
+ Added `flags` argument in `Sandbox.pip_install(...)` method to specify arbitrary `pip` flags when installing Python packages.
+ Updated `beta.LlamaCppInferenceMetadata` class to accept a `Llama` model instance from the `llama-cpp-python` package.
+ Refactored `AccessMode` enumeration to `PredictorAccess` literal type.
+ Refactored `PredictorStatus` enumeration to literal type.

## 0.0.53
+ Added `beta.QnnInferenceMetadata.backend` field for specifying the backend to use for Qualcomm QNN AI inference. Currently, CPU and GPU backends are supported, with HTP backend coming soon.
+ Added `beta.QnnInferenceMetadata.quantization` field for specifying how to quantize a Qualcomm QNN model when running with the HTP backend.
+ Refactored `beta.ONNXInferenceMetadata` metadata type to `beta.OnnxInferenceMetadata`.
+ Refactored `beta.ONNXRuntimeInferenceSessionMetadata` metadata type to `beta.OnnxRuntimeInferenceSessionMetadata`.
+ Removed `fxn.predictions.ready` method. You must manually track whether a predictor is loaded.

## 0.0.52
+ Added `beta.OpenVINOInferenceMetadata` class to compile PyTorch models for inference with Intel OpenVINO.
+ Added `beta.QnnInferenceMetadata` class to lower PyTorch models for inference on Qualcomm accelerators with QNN SDK.
+ Updated `@compile` decorator to preserve type information for decorated prediction functions.

## 0.0.51
+ Minor improvements.

## 0.0.50
+ Fixed import errors in `fxn.compile` module.

## 0.0.49
+ Fixed import errors in `fxn.beta` module.

## 0.0.48
+ Added `beta.LiteRTInferenceMetadata` class to compile PyTorch models for inference with LiteRT (fka TensorFlow Lite).
+ Refactored `beta.GGUFInferenceMetadata` class to `beta.LlamaCppInferenceMetadata`.
+ Upgraded to Function 0.0.35.

## 0.0.47
+ Fixed `Sandbox.upload_file` function failing to upload files when `from_path` is not an absolute path.
+ Fixed `Sandbox.upload_directory` function failing to upload files when `from_path` is not an absolute path.

## 0.0.46
+ Added `metadata` parameter in `@compile` decorator to provide metadata to the compiler.
+ Added `beta.CoreMLInferenceMetadata` class to compile PyTorch models for inference on iOS, macOS, and visionOS with CoreML.
+ Added `beta.ONNXInferenceMetadata` class to compile PyTorch models to ONNX for inference.
+ Added `beta.ONNXRuntimeInferenceSessionMetadata` class to compile ONNXRuntime inference sessions for inference.
+ Added `beta.GGUFInferenceMetadata` class to compile GGUF models for LLM inference.

## 0.0.45
+ Added `fxn source` CLI command to retrieve the native source code for a given prediction.
+ Added `--overwrite` flag in `fxn compile` CLI command to overwrite existing predictor before compiling.

## 0.0.44
+ Added `trace_modules` argument in `@compile` decorator to opt specific modules into tracing and compilation.
+ Added `targets` argument in `@compile` decorator for specifying targets to compile for.
+ Fixed prediction error when prediction output includes a `PIL.Image`.
+ Refactored `fxn.predictions.stream` method to return an `Iterator` instead of `AsyncIterator`.
+ Refactored `Acceleration` enumeration to string literal type.
+ Refactored `RemoteAcceleration` enumeration to string literal type.

## 0.0.43
+ Added `fxn compile` CLI command for access to the Function compiler proof of concept.
+ Added `fxn archive` CLI command for archiving predictors.
+ Added `fxn delete` CLI command for deleting predictors.
+ Refactored `PredictorStatus.Provisioning` enumeration member to `Compiling`.

## 0.0.42
+ Added `fxn.beta.predictions.remote.create` method for creating predictions on remote GPU servers.

## 0.0.41
+ Added support for streaming predictions.
+ Added `fxn.predictions.ready` to check whether a predictor has been preloaded.
+ Added `verbose` parameter in `fxn.predictions.create` method to print prediction progress.
+ Added `--quiet` option in `fxn predict` CLI command to suppress verbose logging.
+ Fixed prediction errors when making passing in `str`, `list`, or `dict` arguments.
+ Fixed invalid data type error when prediction returns a greyscale image.
+ Fixed prediction error in CLI when passing file path as prediction input value.
+ Refactored `Acceleration.Default` enumeration member to `Acceleration.Auto`.
+ Removed `Profile` type. Use `User` type instead.
+ Updated to Function C 0.0.31.

## 0.0.40
+ Fixed errors when `Function` client is created for the first time on a new device.
+ Updated to Function C 0.0.29.

## 0.0.39
+ Fixed errors when `Function` client is created on Windows.

## 0.0.38
+ Function now supports Linux, across `x86_64` and `arm64` architectures.

## 0.0.37
+ Added `fxn --explore` CLI action to explore predictions on [fxn.ai](https://fxn.ai/explore).

## 0.0.36
+ Added `Acceleration.Default` enumeration constant.
+ Added `Acceleration.GPU` enumeration constant for running predictions on the GPU.
+ Added `Acceleration.NPU` enumeration constant forn running predictions on the neural processor.
+ Fixed crash when using `PIL.Image` values returned by edge predictors.
+ Updated to Function C 0.0.26.
+ Removed `Value` type.
+ Removed `PredictorType` enumeration.
+ Removed `fxn.predictors.create` method for creating predictors. [Apply](https://fxn.ai/waitlist) for early access to the new experience.
+ Removed `fxn.predictions.to_object` method.
+ Removed `fxn.predictions.to_value` method.
+ Removed `Predictor.type` field.
+ Removed `Predictor.acceleration` field.
+ Removed `Prediction.type` field.
+ Removed `Acceleration.A40` enumeration constant.
+ Removed `Acceleration.A100` enumeration constant.
+ Removed `fxn create` CLI function.
+ Removed `fxn delete` CLI function.
+ Removed `fxn list` CLI function.
+ Removed `fxn search` CLI function.
+ Removed `fxn retrieve` CLI function.
+ Removed `fxn archive` CLI function.
+ Removed `fxn env` CLI function group.
+ Removed `--raw-outputs` option from `fxn predict` CLI function.
+ Function now requires Python 3.10+.

## 0.0.35
+ Updated to Function C 0.0.18.

## 0.0.34
+ Fixed `fxn` import error caused by `fxn.predictions.stream` function.

## 0.0.33
+ Fixed error in `fxn.predictors.retrieve` function.

## 0.0.32
+ Added missing native libraries.

## 0.0.31
+ Added experimental support for making on-device predictions.
+ Added `PredictionResource.name` field for handling prediction resources with required file names.

## 0.0.30
+ Fixed data type inference when making predictions.

## 0.0.29
+ Minor fixes and improvements.

## 0.0.28
+ Added `fxn create --cloud` CLI shorthand flag for setting the predictor type to `PredictorType.Cloud`.
+ Added `fxn create --edge` CLI shorthand flag for setting the predictor type to `PredictorType.Edge`.
+ Removed `AccessMode.Protected` access mode. Use `AccessMode.Public` or `AccessMode.Private` instead.
+ Removed `fxn.types.tag.parse_tag` function. Use `Tag.from_str` class method instead.
+ Removed `fxn.types.tag.serialize_tag` function. Use `str(Tag)` instead.

## 0.0.27
+ Added support for streaming when making predictions with Function CLI.
+ Added `PredictionResource.type` field for inspecting the type of a prediction resource.
+ Fixed pydantic forward reference errors when constructing `Signature` and `Predictor` instances.
+ Fixed `model_dump` error when making predictions in Google Colab due to outdated `pydantic` dependency.
+ Refactored `fxn.predictions.create` method to accept an `inputs` dictionary instead of relying on keyword arguments.

## 0.0.26
+ Added support for serializing `BytesIO` instances in `fxn.predictions.to_value` method.
+ Refactored `fxn.predictions.to_value` method to `to_object` for clarity.
+ Refactored `fxn.predictions.from_value` method to `to_value` for clarity.
+ Updated `fxn.predictions.to_object` method to always use aliased field names when serializing Pydantic types.

## 0.0.25
+ Fixed JSON serialization errors when using the CLI to perform some operations.

## 0.0.24
+ Added `Function` client class to replace functions on individual API types.
+ Refactored `Value.from_value` method to `fxn.predictions.from_value`.
+ Refactored `Value.to_value` method to `fxn.predictions.to_value`.
+ Changed `Parameter.default_value` field type to `Value`.
+ Removed `CloudPrediction` class. Use `Prediction` class instead.
+ Removed `EdgePrediction` class. Use `Prediction` class instead.

## 0.0.23
+ Added `AccessMode.Protected` enumeration member for working with protected predictors.
+ Added `pydantic` as an explicit dependency.

## 0.0.22
+ Added `Prediction.stream` method for creating streaming predictions.

## 0.0.21
+ Fixed `Value.from_value` method raising exception when serializing a list of Pydantic models.

## 0.0.20
+ Added support for serializing Pydantic models in `Value.from_value` method.

## 0.0.19
+ Added `Parameter.schema` field for inspecting the JSON schema for `dict` and `list` parameters.
+ Fixed `UnboundLocalError` when calling `Value.from_value` method with unsupported value type.

## 0.0.18
+ Switched to more ergonomic loading indicator in CLI.

## 0.0.17
+ Refactored `Predictor.readme` field to `card`.

## 0.0.16
+ Add loading indicator when making predictions in CLI.

## 0.0.15
+ Fixed `Predictor.search` method raising error.

## 0.0.14
+ Added `Dtype.null` constant for working with `None` prediction values.

## 0.0.13
+ Refactored `Feature` class to `Value` for improved clarity.
+ Refactored `UploadType.Feature` enumeration member to `UploadType.Value`.

## 0.0.12
+ Added `Predictor.readme` field for inspecting the readme of a predictor notebook.

## 0.0.11
+ Added `EnumerationMember` class for working with parameters that are enumeration values.
+ Added `Parameter.enumeration` field for inspecting parameters which hold enumeration values.
+ Added `Parameter.default_value` field for inspecting the default value of a predictor parameter.
+ Renamed `Dtype._3d` data type to `model`.
+ Removed `Parameter.string_default` field. Use `Parameter.default_value` field instead.
+ Removed `Parameter.int_default` field. Use `Parameter.default_value` field instead.
+ Removed `Parameter.float_default` field. Use `Parameter.default_value` field instead.
+ Removed `Parameter.bool_default` field. Use `Parameter.default_value` field instead.

## 0.0.10
+ Added `Feature.from_value` class method for creating `Feature` instances from plain Python values.
+ Added `Feature.to_value` method for converting a `Feature` instance to a plain Python value.
+ Added `Predictor.list` class method for listing a user's predictors.
+ Added `fxn list` CLI command for listing a user's predictors.
+ Removed `features` argument in `Prediction.create` method. Use `inputs` kwargs instead.
+ Removed `FeatureInput` class.

## 0.0.9
+ Added `EnvironmentVariable` class for managing predictor environment variables.
+ Added `fxn env` CLI command for managing predictor environment variables.
+ Added Function magics to customize how predictors are provisioned. Use `%load_ext fxn.magic` in your predictor notebook.
+ Fixed `Prediction.create` raising exception when the prediction resulted in an error.
+ Moved `fxn predictors` CLI commands to top-level. You can now use commands like `fxn create` directly.

## 0.0.8
+ Fixed `fxn predictors create` CLI command raising authentication error.

## 0.0.7
+ Fixed `fxn predictors create` CLI command raising error.

## 0.0.6
+ Fixed `fxn predictors create` CLI command raising error.

## 0.0.5
+ Added `Prediction` class for making predictions.
+ Added `fxn predict` CLI command for makong predictions.
+ Updated `Predictor.create` method `type` argument to be optional. Cloud predictors are now the default.

## 0.0.4
+ Added `Predictor.create` class method for creating predictors.
+ Added `fxn predictors create` CLI command for creating predictors.
+ Fixed `User.retrieve` method raising exception when retrieving current user.
+ Fixed `fxn auth logout` CLI command erroring when user was already logged out.

## 0.0.3
+ Added `Signature` type for inspecting predictor signatures.
+ Added `Parameter` type for inspecting predictor signature parameters.
+ Added `Acceleration` enumeration for specifying predictor acceleration.
+ Added `PredictorType` enumeration for specifying predictor type.

## 0.0.2
+ Added Function API types and services.
+ Added command line interface. Run `fxn` in your terminal.

## 0.0.1
+ First pre-release.
