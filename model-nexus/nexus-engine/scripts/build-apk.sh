#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-../nexus-3b-q4_k_m.gguf}"
OUT="${OUT:-dist/nexusnew.apk}"
NATIVE="${NATIVE:-dist/nexus-phone-android}"
WWW="${WWW:-nextchat/out}"
BUILD_ID="${BUILD_ID:-3}"
BUILD_TOOLS_VERSION="${BUILD_TOOLS_VERSION:-35.0.0}"
PLATFORM_VERSION="${PLATFORM_VERSION:-android-35}"
MIN_SDK="${MIN_SDK:-26}"
TARGET_SDK="${TARGET_SDK:-35}"
ANDROID_API="${ANDROID_API:-26}"
BUILD_NATIVE="${BUILD_NATIVE:-0}"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
BT="$SDK/build-tools/$BUILD_TOOLS_VERSION"
ANDROID_JAR="$SDK/platforms/$PLATFORM_VERSION/android.jar"
WORK="$PWD/dist/.apk-build"
KEYSTORE="${KEYSTORE:-${ANDROID_DEBUG_KEYSTORE:-$HOME/.android/debug.keystore}}"
KEYSTORE_PASS="${KEYSTORE_PASS:-android}"
KS="$KEYSTORE"

die() { echo "error: $*" >&2; exit 1; }
need_cmd() { command -v "$1" >/dev/null 2>&1 || die "thiếu $1"; }

[ -f "$MODEL" ] || die "model không tìm thấy: $MODEL"
[ -f "$ANDROID_JAR" ] || die "không thấy $ANDROID_JAR (cài platforms;$PLATFORM_VERSION)"
[ -x "$BT/aapt2" ] && [ -x "$BT/d8" ] && [ -x "$BT/zipalign" ] && [ -x "$BT/apksigner" ] \
  || die "thiếu build-tools $BUILD_TOOLS_VERSION trong $SDK"
for c in zip javac keytool; do need_cmd "$c"; done

export ANDROID_HOME="$SDK"
if [ "$BUILD_NATIVE" = "1" ] || [ ! -f "$NATIVE" ]; then
  echo "[apk] build executable ARM64 cho Android (NDK)..."
  ANDROID_API="$ANDROID_API" scripts/build-phone.sh --android
fi
[ -f "$NATIVE" ] || die "không có binary Android: $NATIVE"
file "$NATIVE" | grep -q aarch64 || die "$NATIVE không phải binary aarch64"
[ -f "$WWW/index.html" ] || die "không thấy static NextChat: $WWW/index.html (chạy BUILD_MODE=export BUILD_APP=1 npx next build trong nextchat/)"

if [ -d "$WORK" ]; then
  chmod -R u+rwx "$WORK" 2>/dev/null || true
  rm -rf "$WORK"
fi
mkdir -p "$WORK/classes" "$WORK/stage/assets"

echo "[apk] compile Java..."
find apk/src/main/java -name '*.java' -print > "$WORK/sources.txt"
javac --release 8 -Xlint:-options -cp "$ANDROID_JAR" -d "$WORK/classes" @"$WORK/sources.txt"

echo "[apk] dex..."
mkdir -p "$WORK/dex"
"$BT/d8" --lib "$ANDROID_JAR" --min-api "$MIN_SDK" \
  --output "$WORK/dex" $(find "$WORK/classes" -name '*.class' -print)
[ -f "$WORK/dex/classes.dex" ] || die "d8 không tạo classes.dex"

echo "[apk] link manifest/resources..."
"$BT/aapt2" link -o "$WORK/base.apk" \
  --manifest apk/AndroidManifest.xml \
  -I "$ANDROID_JAR" --min-sdk-version "$MIN_SDK" \
  --target-sdk-version "$TARGET_SDK"

echo "[apk] unpack base..."
unzip -q "$WORK/base.apk" -d "$WORK/stage"
cp "$WORK/dex/classes.dex" "$WORK/stage/classes.dex"

echo "[apk] thêm assets (model) và native lib (stored không nén)..."
ln -f "$MODEL" "$WORK/stage/assets/model.gguf" 2>/dev/null \
  || cp "$MODEL" "$WORK/stage/assets/model.gguf"
ABI=arm64-v8a
mkdir -p "$WORK/stage/lib/$ABI"
ln -f "$NATIVE" "$WORK/stage/lib/$ABI/libnexus.so" 2>/dev/null \
  || cp "$NATIVE" "$WORK/stage/lib/$ABI/libnexus.so"
chmod 0644 "$WORK/stage/assets/model.gguf"
chmod 0755 "$WORK/stage/lib/$ABI/libnexus.so"

echo "[apk] thêm giao diện NextChat (static export)..."
mkdir -p "$WORK/stage/assets/www"
cp -R "$WWW/." "$WORK/stage/assets/www/"
chmod 0755 "$WORK/stage/assets/www"
find "$WORK/stage/assets/www" -type d -exec chmod 0755 {} +
find "$WORK/stage/assets/www" -type f -exec chmod 0644 {} +

MODEL_LEN=$(stat -c%s "$MODEL")
ENGINE_LEN=$(stat -c%s "$NATIVE")
WWW_LEN=$(find "$WWW" -type f -printf '%s\n' | awk '{s+=$1} END {print s+0}')
cat > "$WORK/stage/assets/build-info.txt" <<EOF
build_id=$BUILD_ID
model_len=$MODEL_LEN
engine_len=$ENGINE_LEN
www_len=$WWW_LEN
EOF
chmod 0644 "$WORK/stage/assets/build-info.txt"

echo "[apk] gói APK (nén tối đa app/www/lib, giữ model.gguf không nén để chạy offline nhanh)..."
rm -f "$WORK/final.apk"
(cd "$WORK/stage" && \
  find . -type f ! -path './assets/model.gguf' -printf '%P\n' | zip -9 -q "$WORK/final.apk" -@ && \
  zip -0 -q "$WORK/final.apk" assets/model.gguf)

echo "[apk] zipalign..."
"$BT/zipalign" -f 4 "$WORK/final.apk" "$WORK/aligned.apk"
rm -f "$WORK/final.apk"

echo "[apk] ký..."
mkdir -p "$(dirname "$KS")"
if [ ! -f "$KS" ]; then
  keytool -genkeypair -keystore "$KS" -storepass android -keypass android \
    -alias androiddebugkey -dname "CN=Android Debug,O=Android,C=US" \
    -validity 10000 -keyalg RSA -keysize 2048 >/dev/null 2>&1
fi
JDK_JAVA_OPTIONS="--enable-native-access=ALL-UNNAMED" "$BT/apksigner" sign --ks "$KS" --ks-pass pass:"$KEYSTORE_PASS" --key-pass pass:"$KEYSTORE_PASS" \
  --out "$WORK/signed.apk" "$WORK/aligned.apk"
rm -f "$WORK/aligned.apk"
mkdir -p "$(dirname "$OUT")"
mv "$WORK/signed.apk" "$OUT"

echo "[apk] verify..."
JDK_JAVA_OPTIONS="--enable-native-access=ALL-UNNAMED" "$BT/apksigner" verify --verbose "$OUT" > "$WORK/verify.log" 2>&1 \
  || die "ký APK không hợp lệ"
head -3 "$WORK/verify.log"
"$BT/aapt2" dump badging "$OUT" | head -4
echo "[apk] entries:"
unzip -l "$OUT" | grep -E "assets/(model.gguf|build-info.txt|www/index.html)|lib/$ABI/libnexus.so|classes.dex|AndroidManifest.xml" \
  | awk '{print $1, $2, $4}'
echo "[apk] xong: $OUT ($(du -h "$OUT" | cut -f1))"
echo "[apk] app: NextChat + model; bật/tắt model bằng switch hoặc API:"
echo "[apk]   GET  http://127.0.0.1:8080/api/model/status"
echo "[apk]   POST http://127.0.0.1:8080/api/model/on"
echo "[apk]   POST http://127.0.0.1:8080/api/model/off"
echo "[apk] cài đặt: cần >2GB trống cho APK + ~2GB khi giải nén model; ARM64/Android $MIN_SDK+"
rm -rf "$WORK"