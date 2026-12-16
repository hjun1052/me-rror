# Me-rror — 웹캠 하나로 만드는 나의 3D 디지털 휴먼

일반 RGB 웹캠으로 얼굴을 여러 각도에서 스캔해 3D로 복원하고, 표정·시선·립싱크·음성 대화(OpenRouter LLM)를 입혀 화면 속의 나와 대화하는 웹앱.

## 실행

```bash
npm install
npm run setup     # MediaPipe 모델/WASM 다운로드 + Python venv(edge-tts, aiohttp)
npm run dev       # 로컬 API 서버(127.0.0.1:8787) + Vite(http://localhost:5173)
```

- OpenRouter 키: 서버 환경변수 `OPENROUTER_API_KEY` 또는 앱 설정에서 입력(기본 sessionStorage, 선택 시 localStorage).
- OpenAI TTS를 쓰려면 `OPENAI_API_KEY` (선택). 기본 음성은 Edge 뉴럴(무료, 키 불필요).
- 권장 브라우저: Chrome / Edge (음성 인식 Web Speech API). Safari도 가능. Firefox는 텍스트 입력만.

## 사용 흐름

1. **얼굴 스캔** — 화면 안내에 따라 고개를 천천히 좌우·상하로 돌림. 11개 각도 목표(필수 7) 진행률 표시, 프레임 품질(선명도·노출·움직임·얼굴 크기·눈 뜸·무표정) 실시간 평가. 선택: 웃음/“아”/“우”/눈썹 올림/찡그림 표정 캡처.
2. **3D 복원** — 다중 시점 형상 융합 → 머리 형상 → 실루엣 보정 → 다중 시점 텍스처 베이킹.
3. **미리보기** — 마우스 회전/확대, 추정 영역 표시, 표정·동작·립싱크 테스트, 저장/삭제.
4. **대화** — 마이크(또는 텍스트)로 대화. 응답은 스트리밍되어 문장 단위로 바로 음성 합성·재생, 입모양·표정·고개 동작 동기화.

## 구현 방식 (요약)

| 영역 | 방법 | 파일 |
|---|---|---|
| 추적 | MediaPipe Face Landmarker (478 랜드마크, 52 블렌드셰이프, 포즈), 로컬 WASM | `src/face/tracker.ts` |
| 형상 복원 | 프레임별 핀홀 역투영(원근 왜곡 보정) → 프레임 포즈 추정(Horn) ↔ 공유 3D 형상 최소제곱 해를 번갈아 갱신. 화면 평면 축은 신뢰, 깊이(z)는 약하게, 정점별 가시성 가중 → 측면 뷰가 코·볼 깊이를 고정 | `src/recon/fuse.ts` |
| 정밀 형상 | 2단계 Loop 세분화(약 1.8만 정점) 위에서 다중 시점 광학 정합(법선 방향 plane-sweep + 패치 NCC)과 단안 깊이(Depth Anything V2 small, 로컬 실행) 융합. 눈·입 테두리는 고정 | `src/recon/photoRefine.ts`, `depthRefine.ts`, `renderMesh.ts` |
| 머리 | 얼굴 외곽에서 해부학적 타원체로 이어지는 두개골 셸 + 세그멘테이션 마스크 기반 visual hull 보정 | `src/recon/head.ts`, `reconstruct.ts` |
| 텍스처 | GPU 투영 베이킹: 뷰별 깊이맵(가림 판정) + UV 공간 래스터화, 가중치 = 정면도⁴ × 프레임 품질 × 인물 마스크. 얼굴 정점은 해당 프레임의 실측 랜드마크로 투영해 눈·입 정합. pull-push 홀 채움 | `src/recon/texture.ts` |
| 리깅 | 해부학 앵커의 조화(harmonic) 가중치 × 변형 규칙 27개 블렌드셰이프(턱 TMJ 회전, 입꼬리, 눈꺼풀-안구 비충돌 등). 캡처한 본인 표정이 있으면 해당 셰이프 대체 | `src/rig/rig.ts`, `src/recon/expressions.ts` |
| 렌더 | 세분화 메시(모프 타깃도 동일 선형 연산) + 정밀 변위, 사진 고주파 기반 미세 노멀맵, 물리 기반 피부 재질 | `src/avatar/avatar.ts` |
| 후처리 | MSAA → GTAO 접촉 그림자(턱 밑·귀 뒤·옷깃·팔과 몸통 사이) → Neutral 톤매핑(0.76 이하 색은 그대로, 하이라이트만 부드럽게) → 약한 S커브·비네팅·필름 그레인. 기본 꺼짐, `?post`로 켜기, `node scripts/shots-post.mjs`로 전후 비교 | `src/avatar/post.ts` |
| 눈 | 사진에서 홍채 언랩, 굴절 각막·캐치라이트, 공막 혈관, 속눈썹·눈물선·눈꺼풀 두께, 눈꺼풀 그림자 | `src/avatar/eyes.ts` |
| 애니메이션 | 깜빡임, 단속성 안구운동, 시선=시청자, 미세 머리 움직임·호흡, 감정/제스처, 발화 비트 끄덕임 | `src/rig/animator.ts` |
| 몸 | Microsoft Rocketbox(MIT) 아바타 12명(여 6, 남 6, 옷차림별)을 Blender로 GLB 변환(머리·머리카락 제거, 뼈 이름 통일). 스캔 머리를 head 뼈에 부착하고 원래 머리의 코 위치에 맞춤, 키에 맞춰 크기 조정, 피부 텍셀만 얼굴 피부색으로 착색 | `src/avatar/body.ts`, `scripts/bodies/build_bodies.py` |
| 몸 동작 | 호흡(쇄골·가슴), 체중 이동, 감정별 자세, 말하기 중 손을 앞으로, 음량 시작점에 손 비트 제스처, 머리 회전을 목·머리 뼈에 분배. 2본 IK 팔 제스처: 손 흔들기·어깨 으쓱·손바닥 펴 설명·가슴에 손(LLM 태그 [wave] [shrug] [explain] [me] 또는 문장 키워드), 들을 때 두 손 모으기·생각할 때 턱 괴기. 몸통 윤곽(팔 제외, 메시에서 생성)으로 팔꿈치·팔뚝·손목·손이 몸을 뚫지 않게 밀어내고, 자세 전환은 손 방향을 쿼터니언으로 0.6 s 교차 전환. `node scripts/eval-body.mjs`로 관통 깊이·프레임 튐 측정 | `src/rig/bodyMotion.ts` |
| 대화 | OpenRouter SSE 스트리밍(로컬 프록시), 문장 분할, `[happy]`/`[nod]` 등 큐 태그(재생 시점에 발화), 다중 턴 기록 | `src/llm/` |
| 음성 | STT: Web Speech(ko-KR). TTS: Edge 뉴럴(단어 경계 타임스탬프) / OpenAI / 브라우저 | `src/speech/`, `server/server.py` |
| 립싱크 | 한글 자모 분해 → 15 비셈, 단어 경계(또는 유성 구간)에 음절 배치 후 각 모음을 실제 음량 봉우리로 당겨 시간 보정, 스무딩 지연을 상쇄하는 선행(0.14 s), 미리 계산한 음량으로 턱 변조. `node scripts/eval-lipsync.mjs`로 오디오 대비 입 움직임 지연·상관 측정 | `src/speech/hangul.ts`, `lipsync.ts` |

## 검증 상태

자동 검증(이 저장소의 스크립트로 재현 가능):

- `npm run check` — 한글→비셈, 스트림 태그/문장 분할 단위 검사.
- `node scripts/check-expressions.mjs` — 표정 델타 계산 검사.
- `node scripts/e2e.mjs <url> <out> --eval` — 합성 피사체의 실제 메시와 ICP 정렬 후 형상 오차(mm) 측정.
- `npm run e2e` — **합성 카메라**(CC-BY 3D 스캔 헤드를 회전 렌더링)로 스캔→복원→미리보기→대화 전 과정을 헤드리스 Chromium에서 실행. 실측 예: 64 프레임/11 키프레임, 재투영 오차 1.83 px(다중 시점) vs 2.94 px(정면 1장), 실제 관측 텍스처 42%, OpenRouter(Gemini 2.5 Flash) → Edge TTS 첫 음성까지 약 2–3초, 재생 중 비셈/턱 가중치 변화 및 감정 큐 확인.
- 가짜 카메라 장치로 `getUserMedia` 경로 동작 확인.

**실제 하드웨어 검증 필요**: 실제 웹캠 얼굴 스캔 품질, 실제 마이크 음성 인식, 스피커 출력과 입모양 체감 동기화는 개발 환경에 카메라/마이크가 없어 사람이 직접 확인해야 합니다. 표정 캡처는 합성 프레임으로만 검증되었습니다.

## 한계 (정직하게)

- RGB 카메라는 깊이를 측정하지 않습니다. 형상은 다중 시점 2D 관측 + MediaPipe의 깊이 추정으로 결합한 추정치이며 정점 468개 해상도(세분화로 매끄럽게 보간)라 주름·미세 굴곡은 텍스처로만 표현됩니다.
- 뒷머리·어깨는 **추정/일반형**입니다(미리보기의 "추정 영역 표시"로 확인). 목 너비는 정면 사진의 피부 영역에서 측정하고, 목 모양·길이는 일반형입니다. 머리카락은 매끈한 표면(가닥 없음)이며, 천장 조명 반사는 텍스처에서 눌러 줍니다.
- 카메라 화각은 머리 회전으로부터 자동 추정(자기 보정)하고, 형상과 맞지 않는 프레임은 제외합니다. 프레임 간 노출·화이트밸런스 차이는 얼굴 랜드마크 기준 게인으로 맞춥니다.
- 머리카락 볼륨은 세그멘테이션 실루엣(visual hull)으로 형상화합니다(2장 이상 사진이 배경으로 보는 곳만 깎음, 사진 밖으로 나간 정수리는 증거 없음으로 처리). 귀 앞쪽 턱 옆으로 늘어진 머리는 머리 부피에 넣지 않습니다.
- 귀는 파라메트릭 3D 귀를 측면 사진의 피부/머리카락 경계에 맞춰 위치·크기를 정하고 그 사진으로 텍스처링합니다(`src/recon/ears.ts`). 귀의 윤곽선은 그 사진의 피부/머리카락 분할로 잘라내므로(투명 처리) 실제 귀 모양을 따르고, 사진 속 귀 피부는 머리 텍스처에서 빼서 귀 뒤에 '납작한 귀 자국'이 남지 않게 합니다. 머리카락이 귀를 가리거나 대머리처럼 머리카락 경계가 없으면 입체 귀를 만들지 않고 머리 표면에 그려진 귀를 그대로 씁니다.
- 디버그: 미리보기의 "디버그용 스캔 파일 내보내기"로 받은 파일을 `public/test/realface/`에 두고 `/?replay=/test/realface/<파일>.json`으로 카메라 없이 재복원할 수 있습니다.
- `node scripts/e2e.mjs <url> <out> --src=<clip> --compare` — 키프레임과 같은 카메라 자세로 아바타를 렌더링해 사진과 비교(머리 실루엣 IoU, 피부색 비율, 나란히 놓은 이미지).
- 단안 깊이(Depth Anything) 융합은 정답 메시 기준으로 오히려 머리 형상 오차를 키워(6.2→7.5 mm) 기본값에서 제외했습니다(`?refine=photo+depthshell`로 실험 가능).
- 절차적 표정은 앵커 기반 근사입니다. 표정 캡처를 하면 미소·입 벌림·입술 모음·눈썹이 본인 움직임으로 대체됩니다.
- Edge TTS는 Microsoft 온라인 낭독 서비스의 비공식 클라이언트입니다. Chrome 음성 인식은 Google 서버로 음성을 보냅니다. 아바타 발화 중에는 에코 방지를 위해 마이크를 음소거합니다(중단 버튼으로 끼어들기).

## 몸 모델 다시 만들기

`public/bodies/*.glb`는 저장소에 포함된 생성물입니다. 바꾸려면:

1. [Microsoft-Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox)의 `Assets/Avatars/Adults/<이름>/`에서 `Export/<이름>.fbx`와 `Textures/*_{body,head}_{color,normal}.tga`를 같은 구조로 받기
2. `Blender -b --python scripts/bodies/build_bodies.py -- <Adults 폴더> public/bodies Female_Adult_01 Male_Adult_08 …`
3. 목록과 이름표는 `src/avatar/body.ts`의 `AVATARS`

## 데이터와 보안

- 카메라 프레임과 얼굴 데이터는 브라우저 안에서만 처리되며 서버로 전송되지 않습니다. 원본 프레임은 저장하지 않습니다.
- 저장은 사용자가 누를 때만 IndexedDB에. "모든 데이터 삭제"로 얼굴 데이터·설정·키를 전부 제거.
- API 키는 서버 환경변수(브라우저로 노출되지 않음) 또는 사용자가 입력한 키(sessionStorage 기본).

## 크레딧 / 라이선스

- 이 프로젝트 코드 — MIT (`LICENSE`). 아래 서드파티 자산은 각자의 라이선스를 따릅니다.
- MediaPipe Face Landmarker, Selfie Multiclass Segmenter, canonical face model — Apache-2.0 (Google).
- 몸·옷 — Microsoft Rocketbox Avatar Library, MIT (Copyright (c) Microsoft Corporation, `public/bodies/LICENSE-Rocketbox.txt`).
- 테스트용 헤드 스캔 `public/test/LeePerrySmith.glb` — Lee Perry-Smith, Infinite-Realities, CC BY 3.0 (three.js 예제 경유). 테스트 모드 전용.
- three.js (MIT), edge-tts (LGPL-3.0, 로컬 서버 전용).
