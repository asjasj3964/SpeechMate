import fs from 'fs'; // fs: Node.js 파일 시스템 모듈
import path from 'path'; // 파일 경로를 안전하게 조합하기 위함
import { spawn, execFileSync } from 'child_process';
// 외부 프로그램 실행하기 위함 ex. ffmpeg, whisper-cli, piper

const inputAudioPath = process.argv[2];
// ex. yarn start ./sample.mp3 실행 ⬇️
//  process.argv
//   [
//     "C:\\Program Files\\nodejs\\node.exe",
//     "src\\free-local-agent.ts",
//     "./sample.mp3" <-- ✅
//   ]

if (!inputAudioPath) {
  // 사용자가 음성 파일 경로를 입력하지 않았다면
  console.error('사용법: yarn start ./sample.mp3');
  process.exit(1);
}

if (!fs.existsSync(inputAudioPath)) {
  // 입력한 경로에 실제 파일이 존재하지 않는다면
  console.error('입력 음성 파일을 찾을 수 없습니다:', inputAudioPath);
  process.exit(1);
}

const WHISPER_CLI = 'C:\\whisper\\whisper-cli.exe'; // whisper.cpp 실행 파일
const WHISPER_MODEL = './models/ggml-small.bin'; // whisper.cpp가 사용할 모델 파일

const PIPER_CLI = 'C:\\piper\\piper.exe'; // piper 실행 파일
const PIPER_MODEL = './models/piper-kss-korean.onnx'; // piper가 사용할 음성 모델

const OLLAMA_MODEL = 'qwen2.5:7b'; // Ollama에서 사용할 LLM

const SAMPLE_RATE = 16000; // 1초에 샘플을 16000개 사용
const CHANNELS = 1; // 오디오 채널 수
const BYTES_PER_SAMPLE = 2; // 샘플 하나가 차지하는 바이트 수

const CHUNK_MS = 100; // 0.1초마다 소리 크기 검사
const CHUNK_BYTES =
  SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE * (CHUNK_MS / 1000);
// ffmepeg로부터 받은 PCM 데이터를 3200-byte씩 끊어서 분석

const SILENCE_THRESHOLD = 500; // 소리가 음성인지 침묵인지 판단하는 기준 (RMS > 500이면 음성)
const SILENCE_DURATION_MS = 2000; // 음성 이후 700ms 동안 침묵이 이어지면 발화가 끝났다 판단
const MIN_SPEECH_MS = 400; // 최소 발화 길이

const outputDir = path.join(process.cwd(), 'output'); // 현재 작업 폴더 아래에 output 경로를 만듦
const utteranceDir = path.join(outputDir, 'utterances'); // 사용자의 발화 음성을 저장할 폴더 경로
const answerDir = path.join(outputDir, 'answers'); // AI 답변 음성을 저장할 폴더 경로

fs.mkdirSync(outputDir, { recursive: true }); // output 폴더 생성
fs.mkdirSync(utteranceDir, { recursive: true }); // output/utterances 폴더 생성
fs.mkdirSync(answerDir, { recursive: true }); // output/answers 폴더 생성
// recursive: true -> 이미 폴더가 존재해도 오류 발생 X

let utteranceIndex = 1; // 몇 번째 발화인지

let currentBuffers: Buffer[] = []; // 현재 발화의 PCM 오디오 조각들을 모아두는 배열
let currentSpeechMs = 0; // 현재 발화에서 음성으로 감지된 총 시간
let silenceMs = 0; // 음성 뒤 침묵이 얼마나 이어졌는지
let speaking = false; // 현재 발화가 시작된 상태

function pcm16ToWavBuffer( // raw PCM 데이터에 WAV 헤더를 붙여 재생 가능한 WAV 파일 데이터로 바꿈
  pcmBuffer: Buffer, // 실제 PCM 오디오 데이터
  sampleRate = SAMPLE_RATE, // 샘플레이트를 받음
  channels = CHANNELS // 채널 수를 받음
): Buffer {
  // Node.js Buffer를 반환
  const byteRate = sampleRate * channels * BYTES_PER_SAMPLE; // 1초당 오디오 데이터가 몇 바이트인지 계산
  const blockAlign = channels * BYTES_PER_SAMPLE; // 한 샘플 프레임의 크기 계산
  const wavHeader = Buffer.alloc(44); // 44-byte 빈 WAV 헤더 생성

  wavHeader.write('RIFF', 0); // 0번 위치부터 RIFF 문자열 기록
  wavHeader.writeUInt32LE(36 + pcmBuffer.length, 4); // 파일 크기 정보 기록
  wavHeader.write('WAVE', 8); // WAVE 오디오 파일
  wavHeader.write('fmt ', 12); // 오디오 포맷 정보 영역의 시작
  wavHeader.writeUInt32LE(16, 16); // 포맷 정보 영역의 크기
  wavHeader.writeUInt16LE(1, 20); // 오디오 포맷 코드 기록
  wavHeader.writeUInt16LE(channels, 22); // 오디오 채널 수 기록 (현재: 1)
  wavHeader.writeUInt32LE(sampleRate, 24); // 샘플레이트 기록 (현재: 16000Hz)
  wavHeader.writeUInt32LE(byteRate, 28); // 초당 byte 수 기록
  wavHeader.writeUInt16LE(blockAlign, 32); // 한 샘플 프레임의 byte 크기 기록
  wavHeader.writeUInt16LE(16, 34); // 샘플 하나의 bit 수 기록
  wavHeader.write('data', 36); // 실제 오디오 데이터 영역의 시작
  wavHeader.writeUInt32LE(pcmBuffer.length, 40); // PCM 데이터 크기 기록

  return Buffer.concat([wavHeader, pcmBuffer]); // WAV 헤더와 PCM 오디오 데이터를 하나로 합침
}

// 소리 크기 계산 함수
function calculateRms(buffer: Buffer): number {
  // 오디오 정크의 RMS(소리의 평균적 크기) 값 계산
  let sum = 0; // 각 샘플의 제곱값을 모두 더함
  const sampleCount = buffer.length / 2;
  // PCM16은 샘플 하나가 2-byte, 전체 byte 수를 2로 나눠 샘플 개수를 구함

  for (let i = 0; i < buffer.length; i += 2) {
    // 버퍼를 2-byte씩 읽음
    const sample = buffer.readInt16LE(i); // 현재 위치서 16-bit signed integer 샘플 하나를 읽음
    sum += sample * sample; // 샘플 값을 제곱해서 누적
  }

  return Math.sqrt(sum / sampleCount); // 샘플 제곱 평균의 제곱근 = RMS
}

// 사용자 발화를 WAV로 저장하는 함수
function saveUtteranceWav(pcmBuffers: Buffer[], index: number): string {
  // PCM 조각 배열과 발화 번호를 받아 WAV 파일로 저장 후 경로 반환
  const pcm = Buffer.concat(pcmBuffers); // 여러 PCM 조각을 하나의 긴 PCM 데이터로 함침
  const wav = pcm16ToWavBuffer(pcm); // PCM 데이터에 WAV 헤더를 붙임

  const filename = `utterance_${String(index).padStart(3, '0')}.wav`; // 파일명 생성 ex. utterance_001.wav
  const filePath = path.join(utteranceDir, filename); // 전체 저장 경로 생성

  fs.writeFileSync(filePath, wav); // WAV 데이터를 파일로 저장

  return filePath;
}

// Whisper.cpp로 음성을 텍스트로 변환하는 함수
function transcribeWithWhisper(wavPath: string): string {
  // WAV 파일 경로로 whisper.cpp로 STT 수행
  const result = execFileSync(
    // 외부 실행 파일을 동기 방식으로 실행
    WHISPER_CLI, // 실행 프로그램
    [
      '-m', // 모델 파일 지정 옵션
      WHISPER_MODEL,
      '-f', // 입력 음성 파일 지정
      wavPath,
      '-l', // 음성 언어 지정
      'ko', // 한국어
      '-otxt', // 결과를 TXT 파일로 저장
      '-of', // 출력 파일의 기본 이름 지정
      wavPath.replace('.wav', ''),
      // output/utterances/utterance_001.wav -> output/utterances/utterance_001.txt
    ],
    {
      encoding: 'utf-8', // whisper의 터미널 출력값을 UTF-8 문자열로 받음
      stdio: ['ignore', 'pipe', 'ignore'],
    }
  );

  const txtPath = wavPath.replace('.wav', '.txt'); // whisper가 만든 TXT 파일 경로 계산

  if (fs.existsSync(txtPath)) {
    // TXT 파일이 실제로 만들어졌는지
    return fs.readFileSync(txtPath, 'utf-8').trim(); // TXT 파일 내용을 읽고 앞뒤 공백 제거 후 반환
  }

  return result.trim(); // TXT 파일이 없으면 whisper 명령어의 터미널 출력 결과 반환
}

// Ollama에 답변 요청
async function askOllama(prompt: string): Promise<string> {
  // 사용자 텍스트를 Ollama에 보내고 AI 답변을 문자열로 반환 (async -> 내부서 비동기 HTTP 요청 사용)
  const response = await fetch('http://localhost:11434/api/generate', {
    // 현재 PC서 실행 중인 Ollama 서버에 HTTP 요청을 보냄
    method: 'POST', // 데이터를 서버로 전송
    headers: {
      // 요청 본문이 JSON 형식임을 Ollama에 알림
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      // 자바스크립트 객체를 JSON 문자열로 변환
      model: OLLAMA_MODEL, // 사용할 Ollama 모델 지정
      // LLM에게 역할 설명
      prompt: `너는 사용자의 말을 듣고 해당 발언이 모범 답변인지 알려주는 AI야. 사용자는 어떤 회사의 신입 상담원이고, 너는 그 신입 상담원을 교육하는 AI인 거지. 반드시 아래의 규칙을 따라서 자연스럽게 한국어로 답변해주길 바라.
      규칙: 
      - 반드시 한국어로 말할 것
      - 중국어, 영어, 일본어를 절대 사용하지 않을 것
      - 번역하지 않을 것
      - 사용자의 말에 자연스럽게 대답만 할 것
      - 사용자의 말을 분석하지 않을 것
      - 답변은 4~6문장으로 할 것

사용자:
${prompt}

답변:`,
      stream: false, // 답변을 스트리밍이 아닌 모두 생성 뒤 한 번에 받음
    }),
  });

  if (!response.ok) {
    // HTTP 요청이 성공했는지
    throw new Error(`Ollama 요청 실패: ${response.status}`);
  }

  const data = await response.json(); // Ollama 응답을 JSON에서 자바스크립트 객체로 변환
  return data.response.trim(); // 응답에서 실제 AI 답변 문자열만 꺼내 반환
}

// piper로 답변 음성 생성
function synthesizeWithPiper(text: string, index: number): Promise<string> {
  const filename = `answer_${String(index).padStart(3, '0')}.wav`; // 답변 음성 파일 이름
  const outputPath = path.join(answerDir, filename); // 답변 음성을 저장할 전체 경로

  const piper = spawn(PIPER_CLI, [
    // Piper 실행 파일을 비동기로 실행
    '--model', // 사용할 TTS 모델 지정
    PIPER_MODEL,
    '--output_file', // 생성할 WAV 파일 경로 지정
    outputPath,
  ]);

  piper.stdin.write(text); // Piper 프로그램의 표준 입력으로 AI 답변 텍스트 전달
  piper.stdin.end(); // 텍스트 입력이 끝났음을 piper에게 전달

  // piper 실행이 끝날 때까지 기다림
  return new Promise<string>((resolve, reject) => {
    piper.on('close', (code) => {
      // piper 프로세스 종료 시 실행
      if (code === 0) resolve(outputPath); // 종료 코드가 0이면 종료
      else reject(new Error(`Piper 종료 코드: ${code}`)); // 0이 아니면 실패 처리
    });

    piper.on('error', reject); // piper 실행 실패 시 Promise 실패 처리
  });
}

// 발화 하나를 처리하는 함수
async function processUtterance(pcmBuffers: Buffer[]) {
  const index = utteranceIndex++;

  const utterancePath = saveUtteranceWav(pcmBuffers, index); // 현재 발화 PCM 데이터를 WAV로 저장

  //console.log(`\n[발화 저장] ${utterancePath}`);

  const userText = transcribeWithWhisper(utterancePath);
  // whisper.cpp로 발화 음성을 텍스트로 변환

  if (!userText) {
    // STT 결과가 빈 문자열인지
    console.log('[STT 결과 없음]');
    return;
  }

  console.log(`✌️ USER: ${userText}\n`);

  const answer = await askOllama(userText); // 사용자 텍스트를 Ollama에 보내 답변을 받음

  console.log(`🗣️ AI: ${answer}\n`);

  const answerPath = await synthesizeWithPiper(answer, index);
  // AI 답변을 piper로 음성 변환 후 파일 저장이 끝날 때까지 기다림

  //console.log(`[답변 음성 저장] ${answerPath}\n`);
}

// 메인 함수
async function main() {
  console.log('💛 신입 상담원 응대 훈련 AI 에이전트 시작 💛\n');

  const ffmpeg = spawn('ffmpeg', [
    // ffmpeg 실행
    '-re', // 음성 파일을 실제 재생 속도에 가깝게 읽음 (실시간처럼 한 문장씩 처리)
    '-i', // 입력 음성 파일 지정
    inputAudioPath,
    '-f', // 출력 형식 지정
    's16le',
    '-acodec', // 오디오 코덱 지정
    'pcm_s16le',
    '-ac', // 출력 채널 수 지정
    String(CHANNELS), // 현재: 1
    '-ar', // 샘플레이트 지정
    String(SAMPLE_RATE), // 16000Hz
    'pipe:1', // 변환된 오디오를 ffmpeg의 표준 출력으로 내보냄
  ]);

  let pendingBuffer = Buffer.alloc(0); // ffmpeg에서 받은 데이터 중 100ms 단위로 처리 못한 나머지 데이터 저장
  let processingQueue = Promise.resolve(); // 발화를 순서대로 처리하기 위한 Promise 대기열

  ffmpeg.stdout.on('data', (chunk: Buffer) => {
    // ffmpeg가 PCM 데이터를 내보낼 때마다 실행됨 (chunk: 임의 크기의 PCM 데이터 조각)
    pendingBuffer = Buffer.concat([pendingBuffer, chunk]); // 이전에 남은 데이터와 새 데이터를 합침

    while (pendingBuffer.length >= CHUNK_BYTES) {
      // 100ms 분량인 3200-byte 이상이 남아 있는 동안 반복
      const audioChunk = pendingBuffer.subarray(0, CHUNK_BYTES); // 앞의 3200-byte를 꺼냄
      pendingBuffer = pendingBuffer.subarray(CHUNK_BYTES); // 처리한 3200-byte를 제외하고 나머지만 다시 저장

      const rms = calculateRms(audioChunk); // 현재 100ms 오디오 청크의 소리 크기 계산
      const isVoice = rms > SILENCE_THRESHOLD; // RMS 값이 기준값 500 크면 음성으로 판단

      if (isVoice) {
        // 현재 100ms 구간에 음성이 있을 때
        speaking = true; // 발화가 시작된 상태
        silenceMs = 0; // 음성이 다시 들어오면 누적 침묵 시간을 0으로 초기화
        currentSpeechMs += CHUNK_MS; // 현재 발화 음성 시간을 100ms 증가시킴
        currentBuffers.push(audioChunk); // 현재 음성 청크를 발화 데이터 배열에 저장
      } else {
        // 현재 청크(100ms 구간)가 침묵일 때
        if (speaking) {
          // 음성이 시작된 상태일 때
          silenceMs += CHUNK_MS; // 침묵 시간 ++ 100ms
          currentBuffers.push(audioChunk); // 침묵 구간을 발화 데이터에 포함

          if (silenceMs >= SILENCE_DURATION_MS) {
            // 침묵이 700ms 이상 이어졌다면
            const utteranceBuffers = currentBuffers; // 발화 하나 끝났다 판단

            currentBuffers = []; // 다음 발화를 받기 위해 현재 버퍼 배열 비움
            currentSpeechMs = 0; // 음성 누적 시간 초기화
            silenceMs = 0; // 침묵 시간 초기화
            speaking = false; // 현재 발화 종료

            processingQueue = processingQueue.then(async () => {
              // 다음 현재 발화 처리를 위해 대기열 추가
              await processUtterance(utteranceBuffers); // 발화 저장, STT, LLM, TTS 과정 실행
            });
          }
        }
      }
    }
  });

  ffmpeg.stderr.on('data', () => {}); // ffmpeg는 처리 진행 상황으로 stderr로 계속 출력

  ffmpeg.on('close', async () => {
    // ffmpeg가 입력 파일을 끝까지 읽고 종료했을 때 실행
    if (currentBuffers.length > 0 && currentSpeechMs >= MIN_SPEECH_MS) {
      // 파일 마지막에 아직 처리되지 않은 발화가 남아있다면
      const lastBuffers = currentBuffers; // 마지막 발화 데이터를 별도 변수에 저장

      processingQueue = processingQueue.then(async () => {
        await processUtterance(lastBuffers); // 기존 발화 처리 뒤에 마지막 발화를 대기열에 추가
      });
    }

    await processingQueue; // 모든 발화의 whisper, ollama, piper 처리가 끝날 때까지 기다림

    console.log('🤍 전체 음성 파일 처리 완료 🤍');
  });

  ffmpeg.on('error', (err) => {
    // ffmpeg 프로그램 자체를 실행하지 못했을 때
    console.error('ffmpeg 실행 실패:', err);
  });
}

main().catch((err) => {
  // 메인 함수 실행하고 처리되지 않은 오류 발생 시 잡음
  console.error(err);
  process.exit(1);
});
