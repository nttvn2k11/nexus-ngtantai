# Chạy NEXUS trên điện thoại (Android/Termux)

Bản điện thoại dùng cùng engine và cùng file model như bản PC. Khác biệt
nằm ở build ARM64 (kernel NEON) và **mobile profile** tự áp dụng khi phát
hiện đang chạy trên điện thoại: giới hạn context theo RAM, chỉ dùng cụm
nhân hiệu năng cao (big cores), tắt chờ quay (spin) để tiết kiệm pin,
ngưỡng nhiệt thấp hơn, và không nạp trước (prefault) toàn bộ 2 GiB weights
lúc khởi động.

## 1. Build

### Cách A — build ngay trên điện thoại (đơn giản nhất)

Cài Termux + Rust trong Termux, rồi build trực tiếp (binary native, không
cần cross-compile):

```sh
pkg update && pkg install rust git
# copy thư mục nexus-engine vào điện thoại (hoặc git clone), rồi:
cd nexus-engine
scripts/build-phone.sh          # tự nhận diện aarch64 -> build native
# binary: dist/nexus-phone-android
```

Lần đầu build trên điện thoại cần mạng để tải crates; nếu dependencies đã
cached (hoặc `vendor/`) và máy không có mạng, chạy
`NEXUS_OFFLINE=1 scripts/build-phone.sh`. Script tự phát hiện máy aarch64 và
build native (không cần NDK), đầu ra là `dist/nexus-phone-android`.

### Cách B — cross-build từ PC (có Android NDK)

```sh
make phone-android              # cần ANDROID_NDK_HOME (hoặc NDK dưới ~/Android/Sdk/ndk)
# binary: dist/nexus-phone-android
```

### Cách C — cross-build Linux ARM64 thuần (glibc)

Cho máy ARM Linux / SBC, không phải Termux:

```sh
make phone-linux                # cần gcc-aarch64-linux-gnu
# binary: dist/nexus-phone-linux-gnu
```

> Termux dùng libc của Android chứ không phải glibc, nên trên điện thoại
> hãy dùng Cách A hoặc B (đừng chép bản `linux-gnu` glibc vào Termux).

## 2. Copy model + chạy

File `nexus-3b-q4_k_m.gguf` (~2,0 GB) chép vào điện thoại, tốt nhất vào
thư mục riêng (Termux đọc được bộ nhớ chung qua đường dẫn, hoặc để trong
`~/` của Termux cho chắc). Chạy thử:

```sh
./nexus-phone-android run --model /sdcard/Download/nexus-3b-q4_k_m.gguf \
    --chat --user "Thủ đô của Việt Nam là gì?" --max-tokens 64
```

Mobile profile tự bật trên điện thoại. Muốn tắt (vd. máy tính bảng RAM
lớn, hoặc muốn ép context dài): `NEXUS_MOBILE=0`. Muốn ép bật trên PC:
`NEXUS_MOBILE=1`. Mọi knob vẫn chỉnh được bằng flag như trên PC
(`--ctx`, `--threads`, `--thermal`, …) và luôn thắng mobile profile.

## 3. Mobile profile gồm những gì?

| Knob | Mặc định PC | Trên điện thoại |
|---|---|---|
| Context (không truyền `--ctx`) | 1.000.000 (model nén KV) / 4096 | Theo RAM: ≥6 GiB → 4096, ≥3 GiB → 2048, còn lại → 1024 |
| KV cache | ~566 MiB ở ctx 1M | ~11–30 MiB ở ctx trên |
| Threads | Mọi nhân vật lý | Chỉ cụm big cores (phát hiện qua `cpu_capacity`), tối đa 6 |
| Spin chờ giữa các barrier | 512 vòng | 0 (ngủ ngay, tiết kiệm pin/nhiệt) |
| Nhiệt độ | Auto 76/82 °C | Cool ≤69 °C, trừ 1 nhân, nghỉ xả nhiệt khi nóng |
| Prefault weights | Đọc 2 GiB ngay khi load | Bỏ qua — trang fault dần theo nhu cầu |
| mlock weights | Pin 2 GiB nếu hệ thống cho phép | Tắt — weights là file pages, được thu hồi; `NEXUS_MLOCK=1` để pin nếu máy thoáng |
| Prefill chunk | 256 token | ≤64 token |
| Số lane (`serve`) | 2 | 1 |
| Cửa sổ KV fp16 gần nhất | 4096 token (~256 MiB) | 512 token |

Ước lượng bộ nhớ trước khi chạy:

```sh
./nexus-phone-android mem --model nexus-3b-q4_k_m.gguf
```

Số `mem` in ra cho chính file `nexus-3b-q4_k_m.gguf` (`NEXUS_MOBILE=1`,
đo trên bản x86 dựng từ mã nguồn này):

| Chế độ | Context | KV cache | Workspace | Tổng ước lượng |
|---|---|---|---|---|
| Mặc định PC | 1.000.000 | 565,8 MiB | 51,8 MiB | 2589,5 MiB |
| Mobile (máy ≥6 GiB) | 4096 | 11,1 MiB | 12,9 MiB | 1996,0 MiB |
| Mobile, `--ctx 2048` | 2048 | 10,0 MiB | 12,9 MiB | 1994,9 MiB |

Trọng số mmap luôn là 1971,9 MiB; phần chênh giữa hai bảng gần như toàn bộ
là KV cache ở context 1M của bản PC. Nói cách khác: **điện thoại không tốn
thêm RAM cho weights, chỉ cần bỏ context 1M đi** — và mobile profile làm
điều đó tự động.

Tổng RSS thực tế ≈ weights mmap (1.972 MiB, nhưng Android có thể thu hồi
trang thừa khi thiếu RAM) + KV + workspace (~50 MiB). Máy 4 GB RAM chạy
được nhưng nên đóng các ứng dụng nền; máy ≥6 GB thoải mái hơn.

## 4. Lưu ý quan trọng

- **Đừng dùng `--moe-top-k` nhỏ hơn số experts của model.** Model này
  route tới cả 4 experts; ép top-k=2 cho tốc độ nhanh hơn ~75% nhưng
  output thành rác (đã kiểm chứng). Giữ nguyên mặc định.
- Điện thoại nóng lên sau vài phút là bình thường (máy nén 3B đọc ~2 GB
  weights cho mỗi token). Governor Cool sẽ giảm threads/khoảng nghỉ để
  giữ tốc độ bền thay vì quá nhiệt rồi bị xử lý nhiệt phần cứng bóp cổ.
  Muốn chạy hết sức trong thời gian ngắn: `--thermal off` (đừng dùng
  `--thermal auto`: mobile profile biến `auto` thành `cool`).
- Sạc pin trong lúc chạy dài: inference liên tục xả pin nhanh hơn cả
  việc sạc thường.
- Chạy server cho trình duyệt điện thoại (cùng máy): `--lanes 1` đã là
  mặc định mobile; thêm `--ctx 2048` nếu muốn chừa RAM cho hệ thống.
- Tắt NEON để so sánh hiệu năng (kernel scalar): `NEXUS_NO_NEON=1`.

## 5. Đã kiểm chứng

- C parity harness trên ARM (chạy dưới QEMU): 466.168 checks, 0 failures
  (kernel NEON so với scalar độc lập, gồm cả dequantize so khớp từng phần tử).
- Engine ARM64 chạy dưới QEMU cho output greedy **trùng khớp từng byte**
  với bản x86 AVX2 trên cùng prompt/`--lookahead 0`
  ("Thủ đô của Việt Nam là" → " Hà Nội,").
- Đường build native aarch64 của `scripts/build-phone.sh` đã được sửa để luôn
  đặt output `dist/nexus-phone-android` (trước đó biến output có thể chưa được
  đặt, khiến script dừng ở bước `copy`) và được kiểm tra: kết quả là ELF
  aarch64. Binary ARM64 mới (có đổi mlock mobile) dựng lại; `mem` với
  `NEXUS_MOBILE=1` báo ctx 4096, KV 11,1 MiB, workspace 12,9 MiB (~1996 MiB
  tổng) trên máy 6 GiB, và chạy 2 token dưới QEMU ra output khớp x86.
- Tốc độ trên máy thật chưa đo được trong môi trường phát triển này (QEMU
  mô phỏng chậm hơn máy thật rất nhiều) — hãy đo bằng `bench` trên điện
  thoại của bạn; kỳ vọng vài tok/s trên máy tầm trung và cao hơn trên
  flagship, giảm dần khi máy nóng.

### Số đo tham chiếu trên x86 (không phải điện thoại)

Đo trên Intel Core i5-8350U (4 thread), `nexus-3b-q4_k_m.gguf`, 16 token sinh
ra, `--threads 4`:

| Cấu hình | Decode | Prefill |
|---|---|---|
| PC profile, `--ctx 512`, `--thermal auto` | 4,88 tok/s | 1,17 tok/s (gồm cả lần nạp model) |
| Mobile profile mặc định (auto → cool) | 1,73 tok/s | 3,97 tok/s |
| Mobile profile + `--thermal off` | 6,59 tok/s | 8,13 tok/s |

Chênh lệch 1,73 so với 6,59 là do governor `cool`: nó hạ còn 2 thread và ngủ
5,7 s trong tổng 9,9 s khi package đã ở 77–85 °C. Trên máy thoáng nhiệt (điện
thoại mới, không sạc) mức phạt sẽ nhẹ hơn, nhưng đây là cái giá của mặc định
tiết kiệm pin: **đúng bằng mức đánh đổi chứ không phải lỗi**. Muốn nhanh trong
bao lâu cần biết: `--thermal off`; muốn chat lâu không nóng máy: để mặc định.

Còn tốc độ trên điện thoại thật vẫn là `NOT MEASURED`.

## 6. Khắc phục sự cố

- **Bị Android "giết" ứng dụng (LMK/OOM):** giảm `--ctx 1024`, đóng app
  nền. Mobile mặc định không mlock weights (chỉ trang bịa/đang dùng được giữ),
  nên RAM dùng thấp hơn bản có mlock; kiểm tra bằng lệnh `mem` ở trên. Nếu máy
  thoáng và bạn muốn pin weights: `NEXUS_MLOCK=1`.
- **Script build không tạo binary / dừng lạ:** chạy `bash -x scripts/build-phone.sh`
  trên điện thoại; binary native phải nằm ở `dist/nexus-phone-android`. Nếu
  báo thiếu crate trong lúc build, đó là lúc cần mạng (bỏ `NEXUS_OFFLINE=1`).
- **Chậm ngoài mong đợi:** mobile profile mặc định chạy governor `cool`
  (≤69 °C, trừ 1 nhân, ngủ xả nhiệt) — thử lại với `--thermal off` để biết
  máy nhanh được tới đâu, rồi chọn mức giữa nếu cần chat lâu. Và chắc chắn
  đã dùng bản ARM64 mới (bản x86 cũ không chạy trên điện thoại được).
- **`dist/nexus` (x86) cũ hơn mã nguồn:** `dist/nexus` trong cây này được
  dựng lại bằng `make build`; nếu `nexus mem` in ra `context=1000000` khi
  đặt `NEXUS_MOBILE=1` thì bạn đang cầm bản cũ, hãy build lại.
- **Termux báo `cannot execute binary file`:** dùng nhầm bản linux-gnu
  glibc — build lại theo Cách A/B.
- **Android 15+/trang 16 KB:** dùng NDK mới (script mặc định API 26) để
  binary căn thẳng 16 KB.

## 7. Đóng gói NextChat + model thành app (APK)

App hiện tại là **NEXUS Chat**: gói sẵn giao diện NextChat (static export) + model
`nexus-3b-q4_k_m.gguf` + engine ARM64, chạy trong một màn hình có switch bật/tắt
model. Khi bật, app chạy `nexus serve` trên `127.0.0.1` và phục vụ NextChat qua
local server; tắt thì dừng engine nhả RAM. Có HTTP API cục bộ để bật/tắt/quan sát.

APK gồm:

- `assets/model.gguf`: model `nexus-3b-q4_k_m.gguf` (sha256 `53597128690605a661132423554bc3bc791baf9e99cf8bb4741083f2e5a8588b`),
- `lib/arm64-v8a/libnexus.so`: engine ARM64 cho Android, khai báo
  `android:extractNativeLibs="true"` (legacy packaging) để binary được giải
  nén ra `nativeLibraryDir` và chạy; app không còn copy engine vào `filesDir`.
- `assets/www/`: NextChat static export (`BUILD_MODE=export BUILD_APP=1`),
- `assets/build-info.txt`: build id + kích thước asset để app biết có cần giải nén lại,
- `classes.dex`: `MainActivity` (UI + WebView + giải nén + lifecycle),
  `LocalServer` (serving static + proxy + API toggle), `ModelController`
  (start/stop engine, health, log).

Luồng chạy:

1. Mở app, giải nén giao diện NextChat (`assets/www`) vào `filesDir` (nhanh)
   rồi hiển thị UI; engine nằm trong `lib/arm64-v8a/libnexus.so` và được
   hệ thống Android giải nén ra `nativeLibraryDir` để chạy. Model 2GB giải nén ở nền, progress hiện ở header;
   switch "Model" bị khoá đến khi model xong. Asset đã đúng build id/kích thước
   thì bỏ qua giải nén; lần sau app mở UI ngay.
2. App chạy local server trên `127.0.0.1:8080`, phục vụ NextChat và proxy
   `/v1/*`, `/api/nexus/*`, `/health`, `/tokenize`, `/lens/trace` tới engine
   trên một localhost port nội bộ (chọn tự động).
3. Switch "Model" tắt mặc định. Gửi chat/completions đầu tiên (hoặc POST
   `/api/model/on`) sẽ tự start `nexus serve --name nexus` (mobile profile,
   context theo RAM) nếu engine chưa chạy; proxy chờ `/health` xong rồi proxy
   request. Tắt bằng switch/`/api/model/off` là destroy process. NextChat gọi
   `http://127.0.0.1:8080/v1/...` nên không cần CORS. Khi app đóng
   (onDestroy) engine stop; chuyển app nền thì giữ engine để không nạp lại.
   `/api/model/status` có trường `modelReady`.
4. API cục bộ (chỉ 127.0.0.1):

   | Method | Path | Chức năng |
   |---|---|---|
   | GET | `/api/model/status` | Trạng thái model, port, context, lỗi/log tail |
   | POST | `/api/model/on` | Bật engine (block tới khi ready hoặc lỗi) |
   | POST | `/api/model/off` | Tắt engine |

   Proxy cũng chặn model bị ban (`nextchat`, `ddong`, `app`, `luon`) cho
   `/v1/chat/completions` và `/v1/completions` bằng 403.
   `/api/config` trả cấu hình mặc định; `/api/artifacts` chưa hỗ trợ (501).

Build:

```sh
# 1) build static NextChat (bắt buộc để có assets/www)
cd nextchat
BUILD_MODE=export BUILD_APP=1 npx next build
cd ..

# 2) build APK (dùng dist/nexus-phone-android có sẵn)
scripts/build-apk.sh
# BUILD_NATIVE=1 scripts/build-apk.sh   # build lại binary Android (cần NDK)
# MODEL=/path/model.gguf OUT=/path/NEXUS.apk BUILD_ID=5 scripts/build-apk.sh
```

`build-apk.sh` compile toàn bộ Java, D8, aapt2, copy `assets/www` + build-info,
zipalign, ký. Khi đổi model/engine/www thì tăng `BUILD_ID` và `versionCode`/
`versionName` để app giải nén lại; khi chỉ đổi code app thì tăng `versionCode`/
`versionName` và giữ `BUILD_ID` nếu asset không đổi. Bản hiện tại là 2.5
(versionCode 7, build id 4). Ký mặc định bằng debug keystore
`~/.android/debug.keystore`; release đặt `KEYSTORE`/`KEYSTORE_PASS`.

Cài đặt/usage:

- `adb install -r dist/nexusnew.apk` (cùng package với bản cũ nên update được)
  hoặc copy sang máy và cho phép "cài từ nguồn lạ".
- Cần ~2 GB trống cho APK + ~2 GB khi app giải nén model vào `filesDir`
  (giữ ~5 GB). ARM64 only, Android 8.0+ (minSdk 26, target 35).
- Lần đầu: app hiện UI NextChat sau khi giải nén engine/UI, model giải nén ở
  nền; khi model xong switch mở khả năng dùng. Gửi chat/message đầu tiên sẽ tự
  bật model (không cần switch); switch vẫn dùng để tắt/thủ công. Nếu asset đã
  có, UI mở ngay và model tắt, chat đầu tiên vẫn tự start. Đóng app
  (swipe/finish) là dừng engine; chuyển app nền thì giữ engine để không nạp
  lại. Status hiển thị ctx/đường đi/`modelReady`; nếu lỗi, app hiện thông tin
  và API `/api/model/status` có log tail.
- App không chứa API artifacts; chat text (và các endpoint NEXUS có sẵn) hoạt động.
- APK ~2,07 GB có thể bị installer/Play từ chối; dùng `adb install` trên máy
  đủ dung lượng. Nếu thiếu chỗ, cần tách model ra ngoài APK (chưa làm).

Kiểm tra trong môi trường này:

- `LocalServer` + `ModelController` (pure Java) đã test trên desktop với engine
  x86 + static export: start/stop, restart, `/v1/models`, chat non-stream/stream,
  ban model 403, `/v1/models` 503 khi tắt, static index/JS/SPA fallback, chat
  tự start khi model sẵn sàng, 503 khi model đang giải nén, `/api/model/on`
  bị chặn khi chưa ready, banned không auto-start, allowed auto-start — all pass.
- Đã build static NextChat (`out/`, 7.4 MB) và load bằng headless Chrome: app
  boot, thấy sidebar/textarea; API chat test thông qua local server.
- Fix 2.3 (crash ENOENT `www.tmp/_next/static/chunks/01b72599-...js`):
  `copyAssetDir` không tạo thư mục con trước khi ghi file. Đã sửa: mkdirs cho
  mọi thư mục/parent, nhận diện directory/file chính xác (list/openFd/open),
  dọn `www.tmp`/`www.old` cũ, thay `www` atomical (copy tmp -> verify -> move
  old -> rename -> rollback) dưới static lock, verify `index.html` + chunk JS
  trước khi load WebView. Chunk `01b72599-...` có sẵn trong `nextchat/out` và
  APK; build script custom copy toàn bộ assets (không có Gradle
  ignoreAssetsPattern/aaptOptions loại `_next`).
- APK 2.3 (versionCode 5) đã build với fix extraction trên + UI-first/
  background extraction + proxy auto-start/stop; compile/dex/zipalign/ký/verify
  được và pure Java test auto-start pass.
- APK 2.5 (versionCode 7, build id 4): engine được đóng gói trong
  `lib/arm64-v8a/libnexus.so` với `android:extractNativeLibs="true"`
  (legacy packaging), `MainActivity` chạy từ `nativeLibraryDir`; build script
  không còn stage `assets/nexus`. CSS mobile đã sửa: header một dòng với
  ellipsis tiêu đề, khối lỗi `pre` scroll/wrap trong 100% chiều rộng, composer
  + toolbar có padding/safe-area và placeholder một dòng, sidebar mobile rộng
  `min(86vw, 320px)`. Kiểm tra headless Chrome 280–430px: không horizontal
  overflow, header/composer/toolbar/nút gửi nằm trong viewport, title dài bị
  ellipsis, sidebar "Cuộc trò chuyện mới" hiển thị đầy đủ; pure Java harness
  30/30 pass. Chưa có thiết bị/emulator nên chưa test thực tế extraction và
  chat đầu tiên trên ARM64.
- CLI/engine vẫn hỗ trợ `--stream-lines` cho app/UI tùy chỉnh.
