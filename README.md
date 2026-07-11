# SpeechMate

> 발화 단위 신입 상담원 교육 AI 에이전트

SpeechMate는 고객 상담 녹음 파일을 발화 단위로 감지하고, 각 고객 발언을 텍스트로 변환한 뒤 신입 상담원이 참고할 수 있는 모범 응답을 생성하는 음성 AI 시스템입니다.

## 주요 기능

- 음성 파일의 실시간 속도 스트리밍
- 침묵 기반 발화 구간 감지
- Whisper.cpp 기반 음성 인식
- Ollama 기반 상담 응답 생성
- Piper 기반 답변 음성 생성
- 발화별 응답 음성 파일 저장
- 외부 유료 AI API 없이 로컬 실행

## 처리 흐름

```text
음성 파일
→ FFmpeg PCM 변환
→ 침묵 기반 발화 감지
→ Whisper.cpp STT
→ Ollama LLM
→ Piper TTS
→ 답변 WAV 저장
```

## 모델 설치 안내

다음 모델 파일은 용량 문제로 GitHub 저장소에 포함하지 않았습니다.

### Whisper 모델

- 파일: ggml-small.bin
- 배치 위치: models/ggml-small.bin

### Piper 모델

- 파일:
  - piper-kss-korean.onnx
  - piper-kss-korean.onnx.json
- 배치 위치
  - models/piper-kss-korean.onnx
  - models/piper-kss-korean.onnx.json

### Ollama 모델

- 파일: ollama pull qwen2.5:7b
