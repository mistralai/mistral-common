# Audio

Some of the [Mistral models](https://huggingface.co/mistralai/models), such as Voxtral, listen to audio: they answer questions about it, or transcribe it. The `audio` extra is required to encode their requests:

```sh
pip install "mistral-common[audio]"
```

## Load an audio file

[Audio][mistral_common.tokens.tokenizers.audio.Audio] holds the samples of an audio file:

```python
from huggingface_hub import hf_hub_download

from mistral_common.tokens.tokenizers.audio import Audio

audio_file = hf_hub_download(repo_id="patrickvonplaten/audio_samples", filename="obama.mp3", repo_type="dataset")
audio = Audio.from_file(file=audio_file)

audio.audio_array  # the samples, as a numpy array
audio.sampling_rate  # in Hz
audio.duration  # in seconds
```

It can also be created from a URL with `Audio.from_url`, from a base64 string with `Audio.from_base64` and from bytes with `Audio.from_bytes`. The supported formats are the ones of [soundfile](https://github.com/bastibe/python-soundfile), such as WAV, FLAC and MP3.

The channels are averaged to get mono audio. Pass `strict=True` to raise an [AudioDecodeException][mistral_common.exceptions.AudioDecodeException] for audio with several channels instead.

## Chat completion

The audio is a chunk in the `content` of a [UserMessage][mistral_common.protocol.instruct.messages.UserMessage]:

- an [AudioChunk][mistral_common.protocol.instruct.chunk.AudioChunk] contains the audio file, as bytes or as a base64 string. `AudioChunk.from_audio` creates one from an `Audio`.
- an [AudioURLChunk][mistral_common.protocol.instruct.chunk.AudioURLChunk] contains its address: an `http(s)://` URL, a `file://` URI or a `data:` URL. The file is loaded when the request is encoded.

```python
from mistral_common.protocol.instruct.chunk import AudioChunk, TextChunk
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

tokenizer = MistralTokenizer.from_hf_hub("mistralai/Voxtral-Mini-3B-2507")

request = ChatCompletionRequest(
    messages=[
        UserMessage(
            content=[
                AudioChunk.from_audio(audio=audio),
                TextChunk(text="What is the main topic of this speech?"),
            ]
        )
    ]
)
tokenized = tokenizer.encode_chat_completion(request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
```

The output contains:

- the **tokens**: each audio is a `[BEGIN_AUDIO]` token followed by `[AUDIO]` tokens, that the model replaces with the features of its audio encoder.
- the **audios**: the `Audio` objects to give to the audio encoder, resampled and padded for the model.

The [AudioConfig][mistral_common.tokens.tokenizers.audio.AudioConfig] of the tokenizer defines the sampling rate of the model, the duration of an `[AUDIO]` token and the padding:

```python
audio_config = tokenizer.instruct_tokenizer.audio_encoder.audio_config

audio_config.sampling_rate  # in Hz
audio_config.frame_rate  # number of [AUDIO] tokens per second
audio_config.chunk_length_s  # the audio is padded to a multiple of this duration, in seconds
```

Tokenizers of versions `v7` and `v11` do not accept a system prompt in a conversation that contains audio.

## Transcription

A [TranscriptionRequest][mistral_common.protocol.transcription.request.TranscriptionRequest] contains the audio file, as bytes or as a base64 string, and optionally the language of the speech:

```python
from pathlib import Path

from mistral_common.protocol.transcription.request import TranscriptionRequest

request = TranscriptionRequest(audio=Path(audio_file).read_bytes(), language="en")
tokenized = tokenizer.encode_transcription(request)
```

### Realtime transcription

Realtime models transcribe the speech while they listen to it, with a short delay. The tokenizer of a realtime model only accepts transcription requests with a [StreamingMode][mistral_common.protocol.transcription.request.StreamingMode]:

- `StreamingMode.OFFLINE`: the whole audio is known, it is part of the request.
- `StreamingMode.ONLINE`: the audio is sent to the model while it is recorded. The `audio` of the request is empty.

```python
from mistral_common.protocol.transcription.request import StreamingMode

realtime_tokenizer = MistralTokenizer.from_hf_hub("mistralai/Voxtral-Mini-4B-Realtime-2602")

request = TranscriptionRequest(audio=Path(audio_file).read_bytes(), streaming=StreamingMode.OFFLINE)
tokenized = realtime_tokenizer.encode_transcription(request)

request = TranscriptionRequest(audio="", streaming=StreamingMode.ONLINE)
tokenized = realtime_tokenizer.encode_transcription(request)
silence_before, silence_after = tokenized.audios
```

The model expects silence before and after the speech. It is already part of the audio of an `OFFLINE` request. For an `ONLINE` request, `tokenized.audios` contains the two silences to send before and after the recorded audio.

`target_streaming_delay_ms` sets the delay between a word and its transcript, in milliseconds. By default, it is the `transcription_delay_ms` of the audio configuration.
