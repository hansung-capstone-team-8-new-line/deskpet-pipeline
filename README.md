# DeskPet Pipeline

**DeskPet의 온디바이스 음성 런타임입니다.** 마이크 입력부터 스트리밍 STT, 경량 의도 라우터, 업무 서비스 호출, 응답 생성, 음성·표정 출력까지를 Swift 액터 모듈로 실행합니다. Jetson Orin Nano 8GB 한 대에서 라우터·출력 모델과 음성 모델을 함께 돌리면서, 느린 외부 호출이 있어도 다음 발화와 화면 반응이 멈추지 않도록 설계했습니다.

> 한성대학교 기업연계 AI캡스톤디자인[A] 8팀 **DeskPet — Eureka Process 연동형 Headless 컴퓨팅 플랫폼**의 일부입니다. 전체 구성은 [아래 관련 저장소](#관련-저장소)를 참고하세요.

## 결과

| 항목 | 결과 | 기준 |
| --- | --- | --- |
| 라우팅 지연 | P50 **118.7ms** (클라우드 LLM 14,104.8ms, 약 118배) | 455건 층화 표본, T4 단일 발화, Gemini 3.5 Flash-Lite와 비교 |
| 의도 분류 정확도 | **100%** (클라우드 LLM 91.73%) | 같은 표본, 4종 의도 |
| 세부 동작 정확도 | **99.75%** (클라우드 LLM 68.79%) | 같은 표본, Eureka 24종 동작 |
| 동시성 회귀 | 62개 테스트(파라미터화 포함 64건) 통과, 데이터 경합 0건 | `swift test --sanitize=thread` |
| 모듈 연결 검증 | 요청·전달·음성 완료 256/256/256, GPU 연산 1,024건, 유실 0건 | `--module-demo`, 모의 모델·장치 |

생성이 없는 일반 명령(표본의 79.8%)은 P50 115.4ms이고, Task·Note 생성을 포함한 명령은 P50 2,270.5ms입니다. Jetson Orin Nano의 목표 지연은 T4 실측을 Roofline으로 환산한 값으로 일반 명령 110~130ms, 생성 포함 600~1,200ms입니다. [검증 기록](docs/validation.md)

## 전체 흐름

```mermaid
flowchart LR
    Mic["마이크 · VAD"] --> STT["스트리밍 STT"]
    Key["텍스트 입력"] --> Router
    STT -->|"final"| Router["의도 라우터<br/>Qwen3.5 0.8B 멀티헤드"]
    Router -->|"eureka · 24종 업무"| Eureka["Eureka 직접 호출"]
    Router -->|"llm · 도구 작업"| Harness["Harness"]
    Router -->|"talk · 일상 대화"| Output["출력 모델<br/>Qwen3.5 2B"]
    Eureka --> Output
    Harness --> Output
    Output --> TTS["TTS"] --> Play["스피커"]
    Output --> Face["표정 · 화면"]
    Output --> Web["웹 대시보드"]
    Reminder["마감 리마인더"] --> Output
```

정형 업무(일정 조회·등록·완료·기한 변경 등)는 상위 LLM을 거치지 않고 Eureka API로 바로 처리하고, 일상 대화는 외부 서버 없이 로컬 출력 모델이 답합니다. PR 리뷰처럼 여러 도구가 필요한 작업만 [Harness](https://github.com/hansung-capstone-team-8-new-line/deskpet-harness)로 넘깁니다.

## 핵심 설계

### 1. 조건부 활성화 멀티헤드 라우터

Qwen3.5 0.8B에 LoRA를 적용한 백본 하나가 은닉 상태를 만들고, 9개 head가 이를 공유합니다. head는 순차 의존성에 따라 **필요한 것만 조건부로 실행**됩니다.

| Head | 방식 | 조건부 실행 |
| --- | --- | --- |
| Intention | 분류 (`eureka` · `llm` · `talk` · `unclear`) | — |
| Operation · Priority | 분류 (Eureka 24종 동작 · 4단계 우선순위) | Gate 1: Intention이 `eureka`일 때 |
| Target · Name · Checkpoint · DueAt | 원문 구간 추출 (업무 · 단계 · 체크포인트 · 기한) | — |
| Task · Note | 자기회귀 생성 (업무 이름 · 설명) | Gate 2: `create` · `add` · `update` 같은 생성 동작일 때 |
| Confidence | 활성화된 head들의 점수로 최종 신뢰도 산출 (MLP) | — |

구간 추출 head는 토큰 경계뿐 아니라 **토큰 안의 문자 경계**도 예측합니다. "보고서를"처럼 조사가 이름과 한 토큰에 붙어 있어도 원문 문자 구간을 정확히 돌려줍니다. 생성이 없는 명령은 분류·추출만으로 끝나므로 지연이 짧습니다.

배포 형식은 **하이브리드 양자화**입니다. 백본은 GGUF Q4_0(일부 텐서는 고정밀), head는 FP16으로 두어 FP16 기준 약 3.5GB이던 모델을 Jetson 메모리 예산 안에 넣었습니다. 둘 다 `llama.cpp` CUDA 백엔드에서 실행합니다. 학습 데이터 90,702건은 정답을 먼저 확정하고 발화를 원자 단위 모듈로 조립하는 방식으로 만들었습니다. [라우터 계약](docs/router-model-contract.md) · [대상별 컨텍스트](docs/router-context.md) · [모델 준비](Models/README.md)

### 2. 완료 슬롯을 예약하는 2단계 모듈

모든 역할 모듈(STT, Router, Eureka, Harness, Output, TTS, Playback, Display)은 같은 구조입니다. **제출 서브모듈**이 입력을 받아 호출을 시작하고, **완료 처리 서브모듈**이 결과를 후처리합니다. 둘 사이에는 모듈의 동시 처리 상한과 같은 크기의 완료 큐가 있습니다.

```mermaid
sequenceDiagram
    participant I as 입력 큐
    participant S as 제출 서브모듈
    participant R as 모델·API·장치
    participant Q as 완료 큐
    participant C as 완료 처리 서브모듈

    I->>S: 요청 A
    S->>R: 호출 A 시작 (슬롯 예약)
    R-->>S: 결과 A
    S->>Q: A 적재
    Q->>C: A 후처리 시작
    I->>S: 요청 B
    S->>R: 남은 슬롯으로 호출 B 시작
    R-->>S: 결과 B
    S->>Q: B 적재 (A 후처리 중에도)
    C-->>S: A 후처리 종료 · 슬롯 반환
    Q->>C: B 후처리 시작
```

요청을 수락할 때 완료 슬롯까지 함께 예약하고, 후처리가 끝나야 반환합니다. 그래서 후처리가 밀리면 새 제출도 자연스럽게 줄어들어 메모리 상한이 고정됩니다. 앞선 요청의 후처리를 기다리지 않고 다음 요청을 시작할 수 있고, 모듈마다 스레드 풀을 복제하지도 않습니다. [Module.swift](Sources/DeskPetPipeline/Module.swift) · [동시성 설계](docs/concurrency-design.md)

| 동시에 진행되는 일 | 지키는 순서 |
| --- | --- |
| 캡처·VAD와 STT | STT는 슬롯 하나로 프레임 순서를 보존하고, `final`만 라우터로 보냅니다. |
| 라우팅·응답 생성과 외부 API | Harness가 요청 A를 처리하는 동안 Router·Output은 요청 B를 처리합니다. |
| 화면·웹과 TTS·재생 | 화면 표시를 기다리지 않고 음성을 재생하고, 첫 PCM이 준비되면 생산과 소비가 겹칩니다. |
| 재생 큐 포화 | TTS만 빈자리를 기다리고 화면·웹은 계속 진행합니다. |

### 3. 단일 전담 스레드 GPU 실행기

라우터·출력 모델 호출은 `GPUExecutor`의 OS 스레드 하나가 모두 제출합니다. C ABI가 작업 핸들을 즉시 돌려주므로, 앞선 호출이 끝나지 않아도 다음 호출을 제출할 수 있고 먼저 끝난 작업부터 결과를 돌려받습니다. 호출자가 취소해도 **백엔드가 물리적 종료를 보고할 때까지 버퍼와 슬롯을 유지**해 비동기 취소에서의 use-after-free를 막습니다. [GPUExecutor.swift](Sources/DeskPetPipeline/GPUExecutor.swift) · [C ABI](native/backend.cpp)

### 4. 반이중 음성 경계

첫 PCM을 쓰기 직전에 입력 세대(epoch)를 바로 무효화하고, 스피커의 물리 재생 종료가 확인된 뒤 300ms가 지나야 입력을 다시 받습니다. 기기가 자기 목소리를 듣거나 늦게 도착한 이전 발화가 끼어드는 일을 막습니다. 발화 앞 자음이 잘리지 않도록 200ms pre-roll을 둡니다.

### 5. 요청과 전달 상태의 분리

`requestId`, `operationId`, `outputId`로 대화 요청, 외부 작업, 전달 결과를 따로 추적합니다. TTS가 실패하면 같은 결과를 화면에 표시하고, 쓰기 응답이 사라지면 `unknown`으로 기록한 뒤 같은 작업 ID로 상태를 조회합니다. Harness의 긴 작업은 접수 안내 뒤 백그라운드에서 이어지고, 늦게 온 결과는 원래 요청과 다시 연결됩니다.

## 사용 모델

| 역할 | 모델 | 런타임 |
| --- | --- | --- |
| 의도 라우터 | Qwen3.5 0.8B + LoRA, 9 head + Confidence (직접 학습) | `llama.cpp` CUDA, 백본 Q4_0 · head FP16 |
| 응답 생성 | Qwen3.5 2B | `llama.cpp` CUDA, Q4_0 |
| VAD · STT | Silero VAD, 한국어 스트리밍 Zipformer | sherpa-onnx |
| TTS | MeloTTS Korean | ONNX Runtime CUDA |
| 감정 | KoELECTRA-Small NSMC | ONNX Runtime |

## 실행

Swift 6이 필요합니다. 장치 연결 패키지를 `../deskpet-hardware/swift`에서 참조하므로 [DeskPet Hardware](https://github.com/hansung-capstone-team-8-new-line/deskpet-hardware)를 같은 상위 폴더에 받아 두세요.

**모델 없이 구조 확인**

```sh
swift test
swift run -c release deskpet-demo --module-demo
```

**Jetson에서 실제 모델로 실행**하려면 [DeskPet Product](https://github.com/hansung-capstone-team-8-new-line/deskpet-product)의 `product.sh`를 사용하세요. 모델 다운로드, 네이티브 빌드, 장치 데몬과 Harness 실행을 한 번에 처리합니다.

**Apple Silicon Mac**에서는 [모델·서비스 설정](docs/native-models.md)을 마친 뒤 `./run.command --check`, `./run.command`로 실행합니다. `--keyboard`는 음성 대신 텍스트로 입력합니다.

| 확인할 동작 | 테스트 |
| --- | --- |
| 완료 처리 중 다음 요청 제출 | [ModuleTests.swift](Tests/DeskPetPipelineTests/ModuleTests.swift) |
| 느린 STT·API·화면·재생과 큐 포화 | [ConcurrencyTests.swift](Tests/DeskPetPipelineTests/ConcurrencyTests.swift) |
| Harness 비동기 접수와 늦은 결과 | [RuleBypassAndAsyncTests.swift](Tests/DeskPetPipelineTests/RuleBypassAndAsyncTests.swift) |

## 관련 저장소

| 저장소 | 역할 |
| --- | --- |
| [deskpet-product](https://github.com/hansung-capstone-team-8-new-line/deskpet-product) | Jetson 통합 실행 진입점 |
| **deskpet-pipeline** | 음성 런타임, 의도 라우터, 모듈 동시성 |
| [deskpet-harness](https://github.com/hansung-capstone-team-8-new-line/deskpet-harness) | Eureka·GitHub·MCP 도구 연동, 안전 확인, 웹 대시보드 |
| [deskpet-hardware](https://github.com/hansung-capstone-team-8-new-line/deskpet-hardware) | 장치 데몬, 표정·귀·오디오, 회로·케이스 설계 |

## 팀

한성대학교 기업연계 AI캡스톤디자인[A] 8팀 뉴라인 · 지도교수 오세종 · 산업체 멘토 레몬클라우드

| 이름 | 담당 |
| --- | --- |
| 손한솔 (팀장) | DeskPet Pipeline, 라우터 모델 학습, Target First 데이터 생성, 3단계 컨텍스트 분리, Harness MCP 범용화, Agent Swarm |
| 김도헌 | LLM Harness, Eureka API·GitHub MCP 게이트웨이, 웹 프론트엔드, LLM Wiki |
| 박종하 | 하드웨어, 회로, 3D 프린팅, 장치 제어 런타임, UI/UX |
