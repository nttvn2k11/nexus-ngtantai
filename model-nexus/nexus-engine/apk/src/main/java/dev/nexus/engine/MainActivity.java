package dev.nexus.engine;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageInfo;
import android.content.res.AssetFileDescriptor;
import android.graphics.Color;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.net.Uri;
import android.os.StatFs;
import android.view.View;
import android.view.ViewGroup;
import android.util.Log;
import android.view.Window;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.webkit.WebResourceError;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.Switch;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.ServerSocket;
import java.nio.charset.StandardCharsets;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class MainActivity extends Activity {
    private static final String ASSET_MODEL = "model.gguf";
    private static final String ASSET_WWW = "www";
    private static final String ASSET_INFO = "build-info.txt";
    private static final String MODEL_FILE = "model.gguf";
    private static final String WWW_DIR = "www";
    private static final String LOG_FILE = "engine.log";
    private static final int PUBLIC_PORT = 8080;
    private static final int BUFFER = 256 * 1024;

    private static final Object WWW_EXTRACTION_LOCK = new Object();

    private File filesDir;
    private File wwwDir;
    private File modelFile;
    private File logFile;
    private SharedPreferences prefs;
    private ModelController controller;
    private LocalServer server;
    private int enginePort;

    private ProgressBar progressBar;
    private TextView progressText;
    private TextView errorText;
    private Button retryButton;
    private WebView webView;
    private TextView statusText;
    private Switch modelSwitch;
    private boolean extracting;
    private boolean toggling;
    private boolean suppressSwitch;
    private boolean lastRunning;
    private boolean extractionDone;
    private boolean modelReady;
    private boolean modelExtracting;
    private ProgressBar modelProgressBar;
    private BuildInfo currentBuildInfo;
    private Handler mainHandler;

    private static final class BuildInfo {
        int buildId;
        long modelLen;
        long engineLen;
        long wwwLen = -1;
    }

    private interface ProgressCb {
        void onProgress(long done, long total);
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        setTitle("NEXUS Chat");
        mainHandler = new Handler(Looper.getMainLooper());
        buildProgressUi();
        new Thread(new Runnable() {
            public void run() {
                initialize();
            }
        }, "initialize").start();
    }

    private void buildProgressUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(android.view.Gravity.CENTER_VERTICAL);
        root.setBackgroundColor(Color.rgb(19, 19, 20));
        int pad = dp(24);
        root.setPadding(pad, dp(32), pad, dp(24));

        TextView title = new TextView(this);
        title.setText("NEXUS Chat");
        title.setTextColor(Color.WHITE);
        title.setTextSize(26f);
        title.setTypeface(null, android.graphics.Typeface.BOLD);
        LinearLayout.LayoutParams titleParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        titleParams.setMargins(0, 0, 0, dp(8));
        root.addView(title, titleParams);

        progressText = new TextView(this);
        progressText.setText("Đang chuẩn bị...");
        progressText.setTextColor(Color.rgb(190, 195, 205));
        progressText.setTextSize(15f);
        root.addView(progressText, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setProgress(0);
        LinearLayout.LayoutParams barParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(6));
        barParams.setMargins(0, dp(20), 0, dp(16));
        root.addView(progressBar, barParams);

        errorText = new TextView(this);
        errorText.setTextColor(Color.rgb(255, 160, 160));
        errorText.setTextSize(14f);
        errorText.setVisibility(View.GONE);
        LinearLayout.LayoutParams errParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        errParams.setMargins(0, 0, 0, dp(16));
        root.addView(errorText, errParams);

        retryButton = new Button(this);
        retryButton.setText("Thử lại");
        retryButton.setTextColor(Color.WHITE);
        retryButton.setBackgroundColor(Color.rgb(55, 95, 180));
        retryButton.setPadding(dp(20), dp(10), dp(20), dp(10));
        retryButton.setVisibility(View.GONE);
        retryButton.setOnClickListener(v -> recreate());
        root.addView(retryButton, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        setContentView(root);
    }

    private void initialize() {
        extracting = true;
        try {
            filesDir = getFilesDir();
            if (filesDir == null || (!filesDir.exists() && !filesDir.mkdirs())) {
                throw new IOException("Không thể truy cập thư mục dữ liệu nội bộ của ứng dụng.");
            }
            wwwDir = new File(filesDir, WWW_DIR);
            modelFile = new File(filesDir, MODEL_FILE);
            logFile = new File(filesDir, LOG_FILE);
            prefs = getSharedPreferences("extracted", MODE_PRIVATE);

            BuildInfo info = readBuildInfo();
            setProgress(0, "Đang kiểm tra dung lượng...");

            boolean modelReady = isFileReady(modelFile, info.modelLen);
            boolean wwwReady = isWwwReady(info);

            if (!modelReady) {
                deleteFile(modelFile);
                deleteFile(new File(filesDir, MODEL_FILE + ".tmp"));
            }
            long need = 0;
            if (!modelReady) {
                need += info.modelLen;
            }
            if (!wwwReady && info.wwwLen >= 0) {
                need += info.wwwLen;
            }
            need += 256L * 1024 * 1024;
            checkSpace(need);

            if (!wwwReady) {
                setProgress(0, "Đang giải nén giao diện...");
                synchronized (WWW_EXTRACTION_LOCK) {
                    if (!isWwwReady(info)) {
                        File wwwTmp = new File(filesDir, WWW_DIR + ".tmp");
                        File wwwOld = new File(filesDir, WWW_DIR + ".old");
                        deleteRecursively(wwwTmp);
                        deleteRecursively(wwwOld);
                        copyAssetDir(ASSET_WWW, wwwTmp);
                        if (!verifyWww(wwwTmp)) {
                            throw new IOException("Giao diện thiếu index.html hoặc chunk JS");
                        }
                        if (wwwDir.exists() && !wwwDir.renameTo(wwwOld)) {
                            throw new IOException("Không thể thay thế giao diện cũ");
                        }
                        if (!wwwTmp.renameTo(wwwDir)) {
                            if (wwwOld.exists() && !wwwOld.renameTo(wwwDir)) {
                                throw new IOException("Không thể khôi phục giao diện cũ");
                            }
                            throw new IOException("Không thể cập nhật giao diện");
                        }
                        deleteRecursively(wwwOld);
                        prefs.edit().putInt("buildId", info.buildId)
                                .putLong("modelLen", info.modelLen)
                                .putLong("engineLen", info.engineLen)
                                .putLong("wwwLen", info.wwwLen)
                                .apply();
                    }
                }
                Log.d("NEXUS", "www ready: " + wwwDir.getAbsolutePath()
                        + " verify=" + verifyWww(wwwDir));
            }
            extractionDone = true;

            File engineExecutable = new File(
                    getApplicationInfo().nativeLibraryDir, "libnexus.so");
            if (!engineExecutable.isFile()) {
                throw new IOException("Không tìm thấy libnexus.so trong "
                        + getApplicationInfo().nativeLibraryDir);
            }
            enginePort = findFreePort();
            controller = new ModelController(engineExecutable, modelFile, enginePort, logFile);
            controller.setModelReady(modelReady);
            server = new LocalServer(PUBLIC_PORT, wwwDir, controller);
            currentBuildInfo = info;
            final boolean initialModelReady = modelReady;
            runOnUiThread(new Runnable() {
                public void run() {
                    showChatUi(initialModelReady);
                    if (!initialModelReady) {
                        startModelExtraction(info);
                    }
                }
            });
        } catch (Throwable t) {
            final String message = t.getMessage() != null ? t.getMessage() : t.toString();
            runOnUiThread(new Runnable() {
                public void run() {
                    showError(message);
                }
            });
        }
    }

    private BuildInfo readBuildInfo() throws IOException {
        BuildInfo info = new BuildInfo();
        boolean found = false;
        try (InputStream is = getAssets().open(ASSET_INFO)) {
            String text = readAll(is);
            found = true;
            for (String line : text.split("\n")) {
                String[] kv = line.split("=", 2);
                if (kv.length != 2) {
                    continue;
                }
                String key = kv[0].trim();
                String value = kv[1].trim();
                try {
                    if (key.equals("build_id")) {
                        info.buildId = Integer.parseInt(value);
                    } else if (key.equals("model_len")) {
                        info.modelLen = Long.parseLong(value);
                    } else if (key.equals("engine_len")) {
                        info.engineLen = Long.parseLong(value);
                    } else if (key.equals("www_len")) {
                        info.wwwLen = Long.parseLong(value);
                    }
                } catch (NumberFormatException ignored) {
                }
            }
        } catch (IOException ignored) {
        }
        if (!found || info.buildId == 0) {
            info.buildId = getVersionCode();
        }
        if (info.modelLen <= 0) {
            info.modelLen = assetLength(ASSET_MODEL);
        }
        return info;
    }

    @SuppressWarnings("deprecation")
    private int getVersionCode() {
        try {
            PackageInfo info = getPackageManager().getPackageInfo(getPackageName(), 0);
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                return (int) info.getLongVersionCode();
            }
            return info.versionCode;
        } catch (Exception e) {
            return 1;
        }
    }

    private boolean isFileReady(File file, long length) {
        return file.isFile() && file.length() == length;
    }

    private boolean isWwwReady(BuildInfo info) {
        if (!wwwDir.isDirectory() || info.wwwLen < 0) {
            return false;
        }
        return prefs.contains("buildId")
                && prefs.getInt("buildId", -1) == info.buildId
                && prefs.getLong("wwwLen", -1) == info.wwwLen
                && directorySize(wwwDir) == info.wwwLen
                && verifyWww(wwwDir);
    }

    private long directorySize(File dir) {
        File[] children = dir.listFiles();
        if (children == null) {
            return 0;
        }
        long size = 0;
        for (File child : children) {
            size += child.isDirectory() ? directorySize(child) : child.length();
        }
        return size;
    }

    private long assetLength(String name) throws IOException {
        try (AssetFileDescriptor afd = getAssets().openFd(name)) {
            return afd.getLength();
        }
    }

    private void copyAsset(String asset, File dest, long total, ProgressCb cb) throws IOException {
        try (AssetFileDescriptor afd = getAssets().openFd(asset);
             InputStream is = afd.createInputStream();
             FileOutputStream os = new FileOutputStream(dest)) {
            byte[] buffer = new byte[BUFFER];
            long done = 0;
            int lastStep = -1;
            int read;
            while ((read = is.read(buffer)) > 0) {
                os.write(buffer, 0, read);
                done += read;
                if (cb != null && total > 0) {
                    int pct = (int) (done * 100 / total);
                    int step = pct / 5;
                    if (step != lastStep) {
                        lastStep = step;
                        cb.onProgress(done, total);
                    }
                }
            }
        }
    }

    private void copyAssetDir(String assetDir, File destDir) throws IOException {
        if (destDir.exists() && !deleteRecursively(destDir)) {
            throw new IOException("Không thể xóa " + destDir);
        }
        if (!destDir.mkdirs()) {
            throw new IOException("Không thể tạo " + destDir);
        }
        copyAssetDir(assetDir, destDir, 0);
    }

    private void copyAssetDir(String assetDir, File destDir, int depth) throws IOException {
        if (depth > 20) {
            throw new IOException("Cây tài liệu quá sâu: " + assetDir);
        }
        if (!destDir.exists() && !destDir.mkdirs()) {
            throw new IOException("Không thể tạo " + destDir);
        }
        String[] children = getAssets().list(assetDir);
        if (children == null) {
            return;
        }
        for (String child : children) {
            String childAsset = assetDir.isEmpty() ? child : assetDir + "/" + child;
            File childDest = new File(destDir, child);
            if (isDirectoryAsset(childAsset)) {
                copyAssetDir(childAsset, childDest, depth + 1);
            } else {
                File parent = childDest.getParentFile();
                if (parent != null && !parent.exists() && !parent.mkdirs()) {
                    throw new IOException("Không thể tạo " + parent);
                }
                try (InputStream in = getAssets().open(childAsset);
                     FileOutputStream out = new FileOutputStream(childDest)) {
                    byte[] buffer = new byte[BUFFER];
                    int read;
                    while ((read = in.read(buffer)) > 0) {
                        out.write(buffer, 0, read);
                    }
                }
            }
        }
    }

    private boolean isDirectoryAsset(String assetPath) {
        String[] children = null;
        try {
            children = getAssets().list(assetPath);
        } catch (IOException ignored) {
        }
        if (children != null && children.length > 0) {
            return true;
        }
        try (AssetFileDescriptor afd = getAssets().openFd(assetPath)) {
            afd.close();
            return false;
        } catch (IOException e1) {
            try (InputStream in = getAssets().open(assetPath)) {
                in.close();
                return false;
            } catch (IOException e2) {
                return true;
            }
        }
    }

    private boolean verifyWww(File dir) {
        File index = new File(dir, "index.html");
        if (!index.isFile()) {
            return false;
        }
        try (InputStream is = new FileInputStream(index)) {
            String html = readAll(is);
            Matcher matcher = Pattern.compile("(?:^|\\s)(?:src|href)=\"([^\"]+)\"")
                    .matcher(html);
            while (matcher.find()) {
                String src = matcher.group(1).split("[?#]", 2)[0];
                if (src.startsWith("/") && !src.startsWith("//")) {
                    if (!new File(dir, src.substring(1)).isFile()) {
                        return false;
                    }
                }
            }
        } catch (IOException e) {
            return false;
        }
        File chunks = new File(dir, "_next/static/chunks");
        if (!chunks.isDirectory()) {
            return false;
        }
        File[] js = chunks.listFiles((file, name) -> name.endsWith(".js"));
        return js != null && js.length > 0;
    }

    private void renameFile(File from, File to) throws IOException {
        if (to.exists() && !to.delete()) {
            throw new IOException("Không thể thay thế " + to.getName());
        }
        if (!from.renameTo(to)) {
            throw new IOException("Không thể hoàn tất ghi " + to.getName());
        }
    }

    private void checkSpace(long need) throws IOException {
        StatFs statFs = new StatFs(filesDir.getAbsolutePath());
        long free = statFs.getAvailableBytes();
        if (free < need) {
            throw new IOException("Không đủ dung lượng: cần ~"
                    + (need / 1024 / 1024) + " MB, còn "
                    + (free / 1024 / 1024) + " MB");
        }
    }

    private int findFreePort() throws IOException {
        ServerSocket socket = new ServerSocket(0);
        try {
            return socket.getLocalPort();
        } finally {
            socket.close();
        }
    }

    private void startModelExtraction(BuildInfo info) {
        modelExtracting = true;
        modelReady = false;
        modelProgressBar.setVisibility(View.VISIBLE);
        modelProgressBar.setProgress(0);
        modelSwitch.setEnabled(false);
        setStatusUi("Đang giải nén model... 0%");
        new Thread(new Runnable() {
            public void run() {
                try {
                    File modelTmp = new File(filesDir, MODEL_FILE + ".tmp");
                    copyAsset(ASSET_MODEL, modelTmp, info.modelLen, new ProgressCb() {
                        public void onProgress(long done, long total) {
                            final int pct = total > 0 ? (int) (done * 100 / total) : 0;
                            runOnUiThread(new Runnable() {
                                public void run() {
                                    modelProgressBar.setProgress(pct);
                                    setStatusUi("Đang giải nén model... " + pct + "%");
                                }
                            });
                        }
                    });
                    renameFile(modelTmp, modelFile);
                    prefs.edit().putInt("buildId", info.buildId)
                            .putLong("modelLen", info.modelLen)
                            .putLong("engineLen", info.engineLen)
                            .putLong("wwwLen", info.wwwLen)
                            .apply();
                    runOnUiThread(new Runnable() {
                        public void run() {
                            controller.setModelReady(true);
                            modelExtracting = false;
                            modelReady = true;
                            modelProgressBar.setVisibility(View.GONE);
                            modelSwitch.setEnabled(true);
                            suppressSwitch = true;
                            modelSwitch.setChecked(false);
                            suppressSwitch = false;
                            lastRunning = false;
                            setStatusUi("Model: đang tắt");
                        }
                    });
                } catch (Throwable t) {
                    final String message = t.getMessage() != null ? t.getMessage() : t.toString();
                    runOnUiThread(new Runnable() {
                        public void run() {
                            controller.setModelReady(false);
                            modelExtracting = false;
                            modelReady = false;
                            modelProgressBar.setVisibility(View.GONE);
                            modelSwitch.setEnabled(false);
                            if (prefs != null) {
                                prefs.edit().remove("buildId").apply();
                            }
                            deleteFile(new File(filesDir, MODEL_FILE + ".tmp"));
                            setStatusUi("Lỗi giải nén model: " + truncate(message, 300));
                        }
                    });
                }
            }
        }, "extract-model").start();
    }

    private void showChatUi(boolean initialModelReady) {
        extracting = false;
        modelReady = initialModelReady;
        modelExtracting = !modelReady;
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.rgb(19, 19, 20));

        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.VERTICAL);
        header.setBackgroundColor(Color.rgb(24, 24, 27));
        int padH = dp(12);
        header.setPadding(padH, dp(8), padH, dp(6));

        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(android.view.Gravity.CENTER_VERTICAL);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);

        TextView title = new TextView(this);
        title.setText("NEXUS Chat");
        title.setTextColor(Color.WHITE);
        title.setTextSize(17f);
        title.setTypeface(null, android.graphics.Typeface.BOLD);
        titleCol.addView(title, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        statusText = new TextView(this);
        statusText.setText(modelReady ? "Model: đang tắt" : "Đang giải nén model... 0%");
        statusText.setTextColor(Color.rgb(175, 180, 190));
        statusText.setTextSize(12f);
        titleCol.addView(statusText, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        topRow.addView(titleCol, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        modelSwitch = new Switch(this);
        modelSwitch.setChecked(false);
        modelSwitch.setEnabled(modelReady);
        topRow.addView(modelSwitch, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        header.addView(topRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        modelProgressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        modelProgressBar.setMax(100);
        modelProgressBar.setProgress(0);
        modelProgressBar.setVisibility(modelReady ? View.GONE : View.VISIBLE);
        LinearLayout.LayoutParams barParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(4));
        barParams.setMargins(0, dp(6), 0, 0);
        header.addView(modelProgressBar, barParams);

        root.addView(header, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        webView = new WebView(this);
        webView.setBackgroundColor(Color.rgb(19, 19, 20));
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setLoadsImagesAutomatically(true);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(false);
        settings.setMediaPlaybackRequiresUserGesture(false);
        webView.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                String url = request.getUrl().toString();
                if (url.startsWith("http://127.0.0.1:8080/")
                        || url.startsWith("https://127.0.0.1:8080/")
                        || url.startsWith("about:blank")) {
                    return false;
                }
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
                } catch (Exception ignored) {
                }
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request,
                    WebResourceError error) {
                // Subresource errors are ignored; the chat UI reports connection failures.
            }
        });
        root.addView(webView, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        modelSwitch.setOnCheckedChangeListener((buttonView, isChecked) -> {
            if (!modelReady || modelExtracting || suppressSwitch || toggling) {
                return;
            }
            toggling = true;
            modelSwitch.setEnabled(false);
            final boolean want = isChecked;
            setStatusUi(want ? "Đang bật model..." : "Đang tắt model...");
            new Thread(new Runnable() {
                public void run() {
                    boolean ok = true;
                    String message = "";
                    try {
                        if (want) {
                            controller.start();
                        } else {
                            controller.stop();
                        }
                    } catch (Throwable t) {
                        ok = false;
                        message = t.getMessage() != null ? t.getMessage() : t.toString();
                    }
                    final boolean finalOk = ok;
                    final String finalMessage = message;
                    runOnUiThread(new Runnable() {
                        public void run() {
                            toggling = false;
                            modelSwitch.setEnabled(true);
                            suppressSwitch = true;
                            modelSwitch.setChecked(finalOk && want);
                            suppressSwitch = false;
                            lastRunning = controller.status().running;
                            if (finalOk) {
                                setStatusUi(want ? "Model: đang bật" : "Model: đang tắt");
                            } else {
                                setStatusUi("Lỗi: " + truncate(finalMessage, 400));
                            }
                        }
                    });
                }
            }, "toggle-model").start();
        });

        setContentView(root);
        webView.loadUrl("http://127.0.0.1:8080/");
        lastRunning = controller.status().running;

        mainHandler.post(new Runnable() {
            public void run() {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                if (controller != null && !toggling && modelReady && !modelExtracting) {
                    ModelController.Status s = controller.status();
                    if (s.running != lastRunning) {
                        lastRunning = s.running;
                        suppressSwitch = true;
                        modelSwitch.setChecked(s.running);
                        suppressSwitch = false;
                    }
                    if (s.running) {
                        setStatusUi("Model: đang bật"
                                + (s.context > 0 ? " (ctx " + s.context + ")" : ""));
                    } else if (s.starting) {
                        setStatusUi("Đang bật model...");
                    } else if (s.error != null) {
                        setStatusUi("Model: dừng - " + truncate(s.error, 300));
                    } else {
                        setStatusUi("Model: đang tắt");
                    }
                }
                mainHandler.postDelayed(this, 2000);
            }
        });
    }

    private void showError(String message) {
        extracting = false;
        if (!extractionDone) {
            if (prefs != null) {
                prefs.edit().remove("buildId").apply();
            }
            if (filesDir != null) {
                deleteFile(new File(filesDir, MODEL_FILE + ".tmp"));
                deleteRecursively(new File(filesDir, WWW_DIR + ".tmp"));
            }
        }
        if (progressText != null) {
            progressText.setText("Không thể khởi động");
        }
        if (errorText != null) {
            errorText.setText("Lỗi: " + truncate(message, 800));
            errorText.setVisibility(View.VISIBLE);
        }
        if (retryButton != null) {
            retryButton.setVisibility(View.VISIBLE);
        }
        if (progressBar != null) {
            progressBar.setEnabled(false);
        }
    }

    private void setProgress(int percent, String text) {
        runOnUiThread(new Runnable() {
            public void run() {
                if (progressBar != null) {
                    progressBar.setProgress(percent);
                }
                if (progressText != null) {
                    progressText.setText(text);
                }
            }
        });
    }

    private void setStatusUi(String text) {
        runOnUiThread(new Runnable() {
            public void run() {
                if (statusText != null) {
                    statusText.setText(text);
                }
            }
        });
    }

    private String truncate(String value, int max) {
        if (value == null) {
            return "";
        }
        String single = value.replace("\r", " ").replace("\n", " ");
        return single.length() <= max ? single : single.substring(0, max) + "...";
    }

    private String readAll(InputStream is) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[BUFFER];
        int read;
        while ((read = is.read(buffer)) > 0) {
            out.write(buffer, 0, read);
        }
        return out.toString("UTF-8");
    }

    private boolean deleteFile(File file) {
        return file == null || !file.exists() || file.delete();
    }

    private boolean deleteRecursively(File file) {
        if (file == null || !file.exists()) {
            return true;
        }
        File[] children = file.listFiles();
        if (children != null) {
            for (File child : children) {
                if (!deleteRecursively(child)) {
                    return false;
                }
            }
        }
        return file.delete();
    }

    private int dp(int value) {
        return (int) (value * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onDestroy() {
        if (controller != null) {
            controller.stop();
            controller = null;
        }
        if (server != null) {
            server.close();
            server = null;
        }
        if (webView != null) {
            webView.destroy();
            webView = null;
        }
        if (mainHandler != null) {
            mainHandler.removeCallbacksAndMessages(null);
        }
        super.onDestroy();
    }
}
