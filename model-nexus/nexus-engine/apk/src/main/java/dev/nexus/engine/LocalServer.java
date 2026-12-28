package dev.nexus.engine;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.net.URLConnection;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class LocalServer {
    private static final int MAX_BODY = 32 * 1024 * 1024;
    private static final int MAX_STATIC_BYTES = 64 * 1024 * 1024;
    private static final String[] BANNED_MODELS = {"nextchat", "ddong", "app", "luon"};
    private static final Pattern MODEL_FIELD = Pattern.compile("\"model\"\\s*:\\s*\"([^\"]*)\"");
    private static final String CONFIG_JSON =
            "{\"needCode\":false,\"hideUserApiKey\":false,\"hideBalanceQuery\":true,"
                    + "\"disableFastLink\":false,\"customModels\":\"\",\"defaultModel\":\"nexus\","
                    + "\"visionModels\":\"\"}";

    private final int port;
    private final File root;
    private final ModelController controller;
    private final String engineBase;
    private final ServerSocket serverSocket;
    private final ExecutorService pool;
    private final Thread acceptThread;
    private volatile boolean running;

    public LocalServer(int port, File root, ModelController controller) throws IOException {
        this.port = port;
        this.root = root.getCanonicalFile();
        this.controller = controller;
        this.engineBase = controller.getEngineBase();
        this.serverSocket = new ServerSocket();
        this.serverSocket.setReuseAddress(true);
        this.serverSocket.bind(new InetSocketAddress("127.0.0.1", port), 64);
        this.pool = Executors.newFixedThreadPool(24);
        this.running = true;
        this.acceptThread = new Thread(new Runnable() {
            public void run() {
                acceptLoop();
            }
        }, "nexus-local-server");
        this.acceptThread.setDaemon(true);
        this.acceptThread.start();
    }

    public void close() {
        running = false;
        try {
            serverSocket.close();
        } catch (IOException ignored) {
        }
        pool.shutdown();
        try {
            if (!pool.awaitTermination(2, TimeUnit.SECONDS)) {
                pool.shutdownNow();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            pool.shutdownNow();
        }
    }

    private void acceptLoop() {
        while (running) {
            try {
                final Socket socket = serverSocket.accept();
                pool.execute(new Runnable() {
                    public void run() {
                        handleSocket(socket);
                    }
                });
            } catch (IOException e) {
                if (running) {
                    System.err.println("[nexus] accept: " + e.getMessage());
                }
            }
        }
    }

    private void handleSocket(Socket socket) {
        try {
            socket.setSoTimeout(10 * 60 * 1000);
            InputStream raw = new java.io.BufferedInputStream(socket.getInputStream(), 16384);
            OutputStream out = socket.getOutputStream();
            String requestLine = readLine(raw);
            if (requestLine == null) {
                return;
            }
            String[] parts = requestLine.split(" ");
            if (parts.length < 2) {
                sendJson(out, 400, "Bad Request", "{\"error\":{\"message\":\"bad request\"}}", false);
                return;
            }
            String method = parts[0].toUpperCase(Locale.US);
            String target = parts[1];
            Map<String, String> headers = new LinkedHashMap<String, String>();
            String line;
            int headerCount = 0;
            while ((line = readLine(raw)) != null) {
                if (line.length() == 0) {
                    break;
                }
                if (++headerCount > 200) {
                    sendJson(out, 431, "Request Header Fields Too Large",
                            "{\"error\":{\"message\":\"too many headers\"}}", false);
                    return;
                }
                int colon = line.indexOf(':');
                if (colon <= 0) {
                    continue;
                }
                String name = line.substring(0, colon).trim().toLowerCase(Locale.US);
                String value = line.substring(colon + 1).trim();
                headers.put(name, value);
            }
            if (method.equals("OPTIONS")) {
                Map<String, String> cors = new LinkedHashMap<String, String>();
                addCors(cors);
                writeHead(out, 204, "No Content", cors, false);
                out.flush();
                return;
            }
            byte[] body = readBody(raw, headers);
            int queryIndex = target.indexOf('?');
            String path = queryIndex >= 0 ? target.substring(0, queryIndex) : target;
            String query = queryIndex >= 0 ? target.substring(queryIndex + 1) : "";
            if (path.startsWith("http://") || path.startsWith("https://")) {
                URL url = new URL(target);
                path = url.getPath();
                if (path == null || path.isEmpty()) {
                    path = "/";
                }
            }
            path = decodePath(path);
            if (path.startsWith("/api/model/")) {
                handleModelApi(method, path, headers, body, out);
                return;
            }
            if (path.equals("/api/config")) {
                sendJson(out, 200, "OK", CONFIG_JSON, method.equals("HEAD"));
                return;
            }
            if (path.equals("/api/artifacts")) {
                sendJson(out, 501, "Not Implemented",
                        "{\"error\":{\"message\":\"artifacts are not supported in this build\"}}",
                        method.equals("HEAD"));
                return;
            }
            if (isProxyPath(path)) {
                String enginePath = enginePathFor(path);
                if (enginePath.equals("/")) {
                    enginePath = "/health";
                }
                if (!query.isEmpty()) {
                    enginePath += "?" + query;
                }
                if (method.equals("POST") && isChatPath(path) && isBannedBody(body)) {
                    sendJson(out, 403, "Forbidden",
                            "{\"error\":{\"message\":\"model is banned by policy\"}}", false);
                    return;
                }
                if (method.equals("POST") && isChatPath(path)) {
                    if (!controller.isModelReady()) {
                        sendJson(out, 503, "Service Unavailable",
                                "{\"error\":{\"message\":\"Model is still being extracted\"}}",
                                false);
                        return;
                    }
                    if (!controller.isRunning()) {
                        try {
                            controller.start();
                        } catch (Exception e) {
                            String message = e.getMessage() != null ? e.getMessage() : e.toString();
                            sendJson(out, 500, "Internal Server Error",
                                    "{\"error\":{\"message\":" + jsonString(message) + "}}",
                                    false);
                            return;
                        }
                    }
                }
                proxy(method, enginePath, headers, body, out);
                return;
            }
            serveStatic(method, path, out);
        } catch (IOException e) {
            System.err.println("[nexus] request: " + e.getMessage());
        } catch (Exception e) {
            System.err.println("[nexus] request error: " + e);
        } finally {
            try {
                socket.close();
            } catch (IOException ignored) {
            }
        }
    }

    private void handleModelApi(String method, String path, Map<String, String> headers,
            byte[] body, OutputStream out) throws IOException {
        if (path.equals("/api/model/status") && (method.equals("GET") || method.equals("HEAD"))) {
            sendJson(out, 200, "OK", controller.statusJson(), method.equals("HEAD"));
            return;
        }
        if (path.equals("/api/model/on") && method.equals("POST")) {
            if (!controller.isModelReady()) {
                sendJson(out, 503, "Service Unavailable",
                        "{\"error\":{\"message\":\"Model is still being extracted\"}}",
                        false);
                return;
            }
            try {
                controller.start();
                sendJson(out, 200, "OK", controller.statusJson(), false);
            } catch (Exception e) {
                String message = e.getMessage() != null ? e.getMessage() : e.toString();
                sendJson(out, 500, "Internal Server Error",
                        "{\"error\":{\"message\":" + jsonString(message) + "}}", false);
            }
            return;
        }
        if (path.equals("/api/model/off") && method.equals("POST")) {
            controller.stop();
            sendJson(out, 200, "OK", controller.statusJson(), false);
            return;
        }
        sendJson(out, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}", false);
    }

    private static boolean isProxyPath(String path) {
        return path.equals("/v1") || path.startsWith("/v1/")
                || path.equals("/health") || path.equals("/tokenize")
                || path.equals("/lens/trace") || path.equals("/v1/lens/trace")
                || path.equals("/api/nexus") || path.startsWith("/api/nexus/");
    }

    private static String enginePathFor(String path) {
        if (path.startsWith("/api/nexus")) {
            if (path.equals("/api/nexus")) {
                return "/health";
            }
            return path.substring("/api/nexus".length());
        }
        return path;
    }

    private static boolean isChatPath(String path) {
        return path.endsWith("/v1/chat/completions") || path.endsWith("/v1/completions");
    }

    private boolean isBannedBody(byte[] body) {
        String json = new String(body, StandardCharsets.UTF_8);
        Matcher matcher = MODEL_FIELD.matcher(json);
        while (matcher.find()) {
            if (isBannedModel(matcher.group(1))) {
                return true;
            }
        }
        return false;
    }

    private static boolean isBannedModel(String model) {
        String n = model.trim().toLowerCase(Locale.US);
        if (n.isEmpty()) {
            return false;
        }
        for (String banned : BANNED_MODELS) {
            if (n.equals(banned)) {
                return true;
            }
            String[] tokens = n.split("[^a-z0-9]+");
            for (String token : tokens) {
                if (banned.equals(token)) {
                    return true;
                }
            }
        }
        return false;
    }

    private void proxy(String method, String enginePath, Map<String, String> headers,
            byte[] body, OutputStream out) throws IOException {
        HttpURLConnection connection = null;
        boolean headSent = false;
        try {
            URL url = new URL(engineBase + enginePath);
            connection = (HttpURLConnection) url.openConnection();
            connection.setRequestMethod(method);
            connection.setConnectTimeout(3000);
            connection.setReadTimeout(10 * 60 * 1000);
            connection.setUseCaches(false);
            connection.setInstanceFollowRedirects(false);
            connection.setDoInput(true);
            connection.setDoOutput(!method.equals("GET") && !method.equals("HEAD"));
            forwardHeader(connection, headers, "content-type");
            forwardHeader(connection, headers, "authorization");
            forwardHeader(connection, headers, "accept");
            forwardHeader(connection, headers, "api-key");
            if (body.length > 0) {
                connection.setFixedLengthStreamingMode(body.length);
                OutputStream bodyOut = connection.getOutputStream();
                bodyOut.write(body);
                bodyOut.flush();
            }
            int code = connection.getResponseCode();
            String contentType = connection.getHeaderField("Content-Type");
            if (contentType == null) {
                contentType = code >= 200 && code < 300
                        ? "text/event-stream"
                        : "application/json; charset=utf-8";
            }
            Map<String, String> responseHeaders = new LinkedHashMap<String, String>();
            responseHeaders.put("Content-Type", contentType);
            String cacheControl = connection.getHeaderField("Cache-Control");
            if (cacheControl != null) {
                responseHeaders.put("Cache-Control", cacheControl);
            }
            String xAccel = connection.getHeaderField("X-Accel-Buffering");
            if (xAccel != null) {
                responseHeaders.put("X-Accel-Buffering", xAccel);
            }
            addCors(responseHeaders);
            writeHead(out, code, responseMessage(code), responseHeaders, !method.equals("HEAD"));
            headSent = true;
            InputStream bodyIn = code >= 200 && code < 300
                    ? connection.getInputStream()
                    : connection.getErrorStream();
            if (!method.equals("HEAD") && bodyIn != null) {
                copy(bodyIn, out);
            }
            out.flush();
        } catch (IOException e) {
            if (headSent) {
                return;
            }
            try {
                sendJson(out, 503, "Service Unavailable",
                        "{\"error\":{\"message\":\"NEXUS engine is not running\"}}", false);
            } catch (IOException ignored) {
            }
        } finally {
            if (connection != null) {
                connection.disconnect();
            }
        }
    }

    private static void forwardHeader(HttpURLConnection connection, Map<String, String> headers,
            String name) {
        String value = headers.get(name);
        if (value != null) {
            connection.setRequestProperty(name, value);
        }
    }

    private void serveStatic(String method, String path, OutputStream out) throws IOException {
        boolean head = method.equals("HEAD");
        String relative = path.equals("/") ? "index.html" : path.substring(1);
        File file = new File(root, relative);
        File canonical = file.getCanonicalFile();
        if (!canonical.getPath().equals(root.getPath())
                && !canonical.getPath().startsWith(root.getPath() + File.separator)) {
            sendJson(out, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}", head);
            return;
        }
        if (canonical.isDirectory()) {
            canonical = new File(canonical, "index.html");
        }
        if (!canonical.isFile()) {
            String last = path.substring(path.lastIndexOf('/') + 1);
            if (!path.startsWith("/_next/") && last.indexOf('.') < 0
                    && new File(root, "index.html").isFile()) {
                canonical = new File(root, "index.html");
            } else {
                sendJson(out, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}", head);
                return;
            }
        }
        if (canonical.length() > MAX_STATIC_BYTES) {
            sendJson(out, 413, "Payload Too Large",
                    "{\"error\":{\"message\":\"file too large\"}}", head);
            return;
        }
        byte[] data = readFile(canonical);
        Map<String, String> headers = new LinkedHashMap<String, String>();
        headers.put("Content-Type", guessMime(canonical.getName()));
        headers.put("Content-Length", String.valueOf(data.length));
        headers.put("Cache-Control", path.startsWith("/_next/static/")
                ? "public, max-age=31536000, immutable"
                : "no-cache");
        addCors(headers);
        writeHead(out, 200, "OK", headers, !head);
        if (!head) {
            out.write(data);
        }
        out.flush();
    }

    private void writeHead(OutputStream out, int code, String message,
            Map<String, String> headers, boolean sendBody) throws IOException {
        out.write(("HTTP/1.1 " + code + " " + message + "\r\n").getBytes(StandardCharsets.ISO_8859_1));
        for (Map.Entry<String, String> entry : headers.entrySet()) {
            out.write((entry.getKey() + ": " + entry.getValue() + "\r\n")
                    .getBytes(StandardCharsets.ISO_8859_1));
        }
        out.write("Connection: close\r\n\r\n".getBytes(StandardCharsets.ISO_8859_1));
        if (!sendBody) {
            out.flush();
        }
    }

    private void sendJson(OutputStream out, int code, String message, String json, boolean head)
            throws IOException {
        byte[] body = json.getBytes(StandardCharsets.UTF_8);
        Map<String, String> headers = new LinkedHashMap<String, String>();
        headers.put("Content-Type", "application/json; charset=utf-8");
        headers.put("Content-Length", String.valueOf(body.length));
        headers.put("Cache-Control", "no-cache");
        addCors(headers);
        writeHead(out, code, message, headers, !head);
        if (!head) {
            out.write(body);
        }
        out.flush();
    }

    private static void addCors(Map<String, String> headers) {
        headers.put("Access-Control-Allow-Origin", "*");
        headers.put("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS");
        headers.put("Access-Control-Allow-Headers", "Content-Type, Authorization, Accept");
        headers.put("Access-Control-Max-Age", "600");
    }

    private static String responseMessage(int code) {
        switch (code) {
            case 200:
                return "OK";
            case 201:
                return "Created";
            case 204:
                return "No Content";
            case 400:
                return "Bad Request";
            case 403:
                return "Forbidden";
            case 404:
                return "Not Found";
            case 413:
                return "Payload Too Large";
            case 416:
                return "Range Not Satisfiable";
            case 429:
                return "Too Many Requests";
            case 500:
                return "Internal Server Error";
            case 501:
                return "Not Implemented";
            case 503:
                return "Service Unavailable";
            default:
                return "OK";
        }
    }

    private static String guessMime(String name) {
        String lower = name.toLowerCase(Locale.US);
        int dot = lower.lastIndexOf('.');
        String ext = dot >= 0 ? lower.substring(dot + 1) : "";
        if (ext.equals("html") || ext.equals("htm")) return "text/html; charset=utf-8";
        if (ext.equals("css")) return "text/css; charset=utf-8";
        if (ext.equals("js") || ext.equals("mjs")) return "application/javascript; charset=utf-8";
        if (ext.equals("json")) return "application/json; charset=utf-8";
        if (ext.equals("jsonl")) return "application/x-ndjson; charset=utf-8";
        if (ext.equals("txt") || ext.equals("log")) return "text/plain; charset=utf-8";
        if (ext.equals("xml")) return "application/xml; charset=utf-8";
        if (ext.equals("svg")) return "image/svg+xml";
        if (ext.equals("png")) return "image/png";
        if (ext.equals("jpg") || ext.equals("jpeg")) return "image/jpeg";
        if (ext.equals("gif")) return "image/gif";
        if (ext.equals("webp")) return "image/webp";
        if (ext.equals("ico")) return "image/x-icon";
        if (ext.equals("woff")) return "font/woff";
        if (ext.equals("woff2")) return "font/woff2";
        if (ext.equals("ttf")) return "font/ttf";
        if (ext.equals("otf")) return "font/otf";
        if (ext.equals("wasm")) return "application/wasm";
        if (ext.equals("map")) return "application/json; charset=utf-8";
        if (ext.equals("webmanifest")) return "application/manifest+json";
        if (ext.equals("txt")) return "text/plain; charset=utf-8";
        return URLConnection.guessContentTypeFromName(name) != null
                ? URLConnection.guessContentTypeFromName(name)
                : "application/octet-stream";
    }

    private static byte[] readFile(File file) throws IOException {
        FileInputStream in = new FileInputStream(file);
        try {
            ByteArrayOutputStream out = new ByteArrayOutputStream((int) Math.min(MAX_STATIC_BYTES, file.length()));
            byte[] buffer = new byte[16384];
            int read;
            while ((read = in.read(buffer)) != -1) {
                out.write(buffer, 0, read);
            }
            return out.toByteArray();
        } finally {
            in.close();
        }
    }

    private static byte[] readBody(InputStream in, Map<String, String> headers) throws IOException {
        String transferEncoding = headers.get("transfer-encoding");
        if (transferEncoding != null && transferEncoding.toLowerCase(Locale.US).contains("chunked")) {
            return readChunked(in);
        }
        String length = headers.get("content-length");
        if (length == null) {
            return new byte[0];
        }
        long size;
        try {
            size = Long.parseLong(length.trim());
        } catch (Exception e) {
            throw new IOException("invalid content-length");
        }
        if (size < 0 || size > MAX_BODY) {
            throw new IOException("request body too large");
        }
        byte[] body = new byte[(int) size];
        readFully(in, body);
        return body;
    }

    private static byte[] readChunked(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        while (true) {
            String line = readLine(in);
            if (line == null) {
                throw new IOException("truncated chunked body");
            }
            int semicolon = line.indexOf(';');
            if (semicolon >= 0) {
                line = line.substring(0, semicolon);
            }
            long size;
            try {
                size = Long.parseLong(line.trim(), 16);
            } catch (Exception e) {
                throw new IOException("invalid chunk size");
            }
            if (size < 0) {
                throw new IOException("invalid chunk size");
            }
            if (size == 0) {
                while (true) {
                    line = readLine(in);
                    if (line == null || line.length() == 0) {
                        break;
                    }
                }
                break;
            }
            if (out.size() + size > MAX_BODY) {
                throw new IOException("request body too large");
            }
            byte[] chunk = new byte[(int) size];
            readFully(in, chunk);
            out.write(chunk, 0, chunk.length);
            readLine(in);
        }
        return out.toByteArray();
    }

    private static String readLine(InputStream in) throws IOException {
        ByteArrayOutputStream line = new ByteArrayOutputStream();
        int value;
        while ((value = in.read()) != -1) {
            if (value == '\n') {
                break;
            }
            if (value != '\r') {
                line.write(value);
            }
        }
        if (value == -1 && line.size() == 0) {
            return null;
        }
        return new String(line.toByteArray(), StandardCharsets.ISO_8859_1);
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

    private static void copy(InputStream in, OutputStream out) throws IOException {
        byte[] buffer = new byte[16384];
        int read;
        while ((read = in.read(buffer)) != -1) {
            out.write(buffer, 0, read);
        }
    }

    private static String decodePath(String path) {
        try {
            return java.net.URLDecoder.decode(path.replace("+", "%2B"), "UTF-8");
        } catch (Exception e) {
            return path;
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
