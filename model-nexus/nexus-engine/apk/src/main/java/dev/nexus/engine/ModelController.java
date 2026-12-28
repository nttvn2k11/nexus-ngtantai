package dev.nexus.engine;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

public class ModelController {
    public static class Status {
        public final boolean running;
        public final boolean starting;
        public final String model;
        public final int port;
        public final int context;
        public final String error;
        public final String logTail;
        public final boolean modelReady;

        Status(boolean running, boolean starting, String model, int port, int context,
                String error, String logTail, boolean modelReady) {
            this.running = running;
            this.starting = starting;
            this.model = model;
            this.port = port;
            this.context = context;
            this.error = error;
            this.logTail = logTail;
            this.modelReady = modelReady;
        }
    }

    private final File executable;
    private final File model;
    private final int port;
    private final File logFile;
    private final int startupTimeoutMs;
    private final String modelId;

    private Process process;
    private volatile boolean starting;
    private volatile boolean running;
    private volatile String error;
    private volatile int context;
    private volatile boolean modelReady;
    private volatile Thread watchdog;
    private volatile boolean stopping;

    public ModelController(File executable, File model, int port, File logFile) {
        this(executable, model, port, logFile, 180000);
    }

    public ModelController(File executable, File model, int port, File logFile, int startupTimeoutMs) {
        this.executable = executable;
        this.model = model;
        this.port = port;
        this.logFile = logFile;
        this.startupTimeoutMs = startupTimeoutMs;
        this.modelId = "nexus";
    }

    public synchronized void start() throws Exception {
        if (running && process != null && process.isAlive()) {
            return;
        }
        if (process != null && process.isAlive() && !running) {
            stopProcess();
        }
        starting = true;
        error = null;
        context = 0;
        Process started = null;
        try {
            boolean logWritable = tryTruncateLog();
            List<String> cmd = new ArrayList<String>();
            cmd.add(executable.getAbsolutePath());
            cmd.add("serve");
            cmd.add("--model");
            cmd.add(model.getAbsolutePath());
            cmd.add("--host");
            cmd.add("127.0.0.1");
            cmd.add("--port");
            cmd.add(String.valueOf(port));
            cmd.add("--name");
            cmd.add(modelId);

            ProcessBuilder pb = new ProcessBuilder(cmd);
            pb.environment().put("NEXUS_MOBILE", "1");
            File dir = model.getParentFile();
            pb.directory(dir != null ? dir : new File("."));
            pb.redirectErrorStream(true);
            if (logWritable) {
                pb.redirectOutput(logFile);
            } else {
                pb.redirectOutput(new File("/dev/null"));
            }
            process = pb.start();
            started = process;

            watchdog = new Thread(new Runnable() {
                public void run() {
                    watchdogLoop();
                }
            }, "nexus-engine-watchdog");
            watchdog.setDaemon(true);
            watchdog.start();

            long deadline = System.currentTimeMillis() + startupTimeoutMs;
            while (System.currentTimeMillis() < deadline) {
                if (started == null || !started.isAlive()) {
                    throw new IOException("Engine đã dừng: " + readLogTail(4000));
                }
                Health health = getHealth(2000);
                if (health.ok) {
                    running = true;
                    context = health.context;
                    error = null;
                    starting = false;
                    return;
                }
                Thread.sleep(400);
            }
            throw new IOException("Thời gian chờ model hết hạn: " + readLogTail(4000));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Đã hủy khởi tạo model", e);
        } catch (Exception e) {
            running = false;
            error = e.getMessage() != null ? e.getMessage() : e.toString();
            if (started != null && started.isAlive()) {
                stopProcess();
            }
            throw e;
        } finally {
            starting = false;
        }
    }

    public synchronized void stop() {
        stopping = true;
        Thread w = watchdog;
        if (w != null) {
            w.interrupt();
        }
        stopProcess();
        process = null;
        watchdog = null;
        running = false;
        starting = false;
        context = 0;
        error = null;
        stopping = false;
    }

    public Status status() {
        boolean alive = process != null && process.isAlive();
        if (!alive && process != null) {
            running = false;
            starting = false;
            if (error == null) {
                error = "Engine đã dừng.";
            }
        }
        String tail = (!running || error != null) ? readLogTail(2000) : null;
        return new Status(running, starting, modelId, port, context, error, tail, modelReady);
    }

    public String statusJson() {
        Status s = status();
        StringBuilder b = new StringBuilder(512);
        b.append("{\"running\":").append(s.running);
        b.append(",\"starting\":").append(s.starting);
        b.append(",\"model\":").append(jsonString(s.model));
        b.append(",\"port\":").append(s.port);
        b.append(",\"context\":").append(s.context);
        b.append(",\"modelReady\":").append(s.modelReady);
        b.append(",\"error\":").append(jsonString(s.error));
        if (s.logTail != null && s.logTail.length() > 0) {
            b.append(",\"logTail\":").append(jsonString(s.logTail));
        }
        b.append('}');
        return b.toString();
    }

    public int getPort() {
        return port;
    }

    public String getEngineBase() {
        return "http://127.0.0.1:" + port;
    }

    public void setModelReady(boolean ready) {
        modelReady = ready;
    }

    public boolean isModelReady() {
        return modelReady;
    }

    public boolean isRunning() {
        return running && process != null && process.isAlive();
    }

    public boolean isStarting() {
        return starting;
    }

    private void watchdogLoop() {
        while (!stopping) {
            try {
                if (process == null || !process.isAlive()) {
                    running = false;
                    if (!stopping) {
                        error = "Engine đã dừng.";
                    }
                    return;
                }
                if (starting) {
                    Thread.sleep(500);
                    continue;
                }
                Health health = getHealth(2000);
                if (health.ok) {
                    running = true;
                    context = health.context;
                    error = null;
                } else if (!running) {
                    if (error == null) {
                        error = "Engine không phản hồi.";
                    }
                }
                Thread.sleep(5000);
            } catch (InterruptedException e) {
                return;
            } catch (Exception e) {
                if (!stopping) {
                    error = e.getMessage() != null ? e.getMessage() : e.toString();
                }
            }
        }
    }

    private static final class Health {
        final boolean ok;
        final int context;

        Health(boolean ok, int context) {
            this.ok = ok;
            this.context = context;
        }
    }

    private Health getHealth(int readTimeoutMs) {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL("http://127.0.0.1:" + port + "/health").openConnection();
            c.setRequestMethod("GET");
            c.setConnectTimeout(1500);
            c.setReadTimeout(readTimeoutMs);
            c.setRequestProperty("Accept", "application/json");
            int code = c.getResponseCode();
            if (code != 200) {
                return new Health(false, 0);
            }
            String body = readAll(c.getInputStream());
            return new Health(true, extractJsonInt(body, "context"));
        } catch (Exception e) {
            return new Health(false, 0);
        } finally {
            if (c != null) {
                c.disconnect();
            }
        }
    }

    private void stopProcess() {
        Process p = process;
        process = null;
        if (p == null) {
            return;
        }
        p.destroy();
        try {
            if (!p.waitFor(5, TimeUnit.SECONDS)) {
                p.destroyForcibly();
                p.waitFor(2, TimeUnit.SECONDS);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            try {
                p.destroyForcibly();
            } catch (Exception ignored) {
            }
        }
    }

    private boolean tryTruncateLog() {
        try {
            File parent = logFile.getParentFile();
            if (parent != null && !parent.exists() && !parent.mkdirs()) {
                return false;
            }
            FileOutputStream out = new FileOutputStream(logFile);
            out.close();
            return logFile.canWrite();
        } catch (IOException e) {
            return false;
        }
    }

    private String readLogTail(int maxBytes) {
        if (!logFile.exists()) {
            return "";
        }
        try {
            RandomAccessFile raf = new RandomAccessFile(logFile, "r");
            try {
                long length = raf.length();
                long start = Math.max(0, length - maxBytes);
                raf.seek(start);
                long count = length - start;
                byte[] data = new byte[(int) count];
                raf.readFully(data);
                return new String(data, "UTF-8");
            } finally {
                raf.close();
            }
        } catch (Exception e) {
            return "";
        }
    }

    private static void readFully(InputStream in, byte[] buffer) throws IOException {
        int offset = 0;
        while (offset < buffer.length) {
            int read = in.read(buffer, offset, buffer.length - offset);
            if (read < 0) {
                break;
            }
            offset += read;
        }
    }

    private static String readAll(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[4096];
        int read;
        while ((read = in.read(buffer)) != -1) {
            out.write(buffer, 0, read);
        }
        return out.toString("UTF-8");
    }

    private static int extractJsonInt(String body, String key) {
        if (body == null) {
            return 0;
        }
        String needle = "\"" + key + "\"";
        int idx = body.indexOf(needle);
        if (idx < 0) {
            return 0;
        }
        idx = body.indexOf(':', idx + needle.length());
        if (idx < 0) {
            return 0;
        }
        idx++;
        while (idx < body.length() && Character.isWhitespace(body.charAt(idx))) {
            idx++;
        }
        int start = idx;
        while (idx < body.length() && (Character.isDigit(body.charAt(idx)) || body.charAt(idx) == '-')) {
            idx++;
        }
        try {
            return Integer.parseInt(body.substring(start, idx));
        } catch (Exception e) {
            return 0;
        }
    }

    private static String jsonString(String value) {
        if (value == null) {
            return "null";
        }
        StringBuilder b = new StringBuilder(value.length() + 16);
        b.append('"');
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '"':
                    b.append("\\\"");
                    break;
                case '\\':
                    b.append("\\\\");
                    break;
                case '\b':
                    b.append("\\b");
                    break;
                case '\f':
                    b.append("\\f");
                    break;
                case '\n':
                    b.append("\\n");
                    break;
                case '\r':
                    b.append("\\r");
                    break;
                case '\t':
                    b.append("\\t");
                    break;
                default:
                    if (c < 0x20) {
                        b.append(String.format("\\u%04x", (int) c));
                    } else {
                        b.append(c);
                    }
            }
        }
        b.append('"');
        return b.toString();
    }
}
