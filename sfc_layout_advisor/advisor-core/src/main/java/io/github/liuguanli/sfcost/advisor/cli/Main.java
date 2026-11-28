package io.github.liuguanli.sfcost.advisor.cli;

import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.LayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.capability.CapabilityRegistry;
import io.github.liuguanli.sfcost.advisor.capability.Method;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Command line:
 *
 * <pre>
 *   capabilities [--system hudi --version 1.2.1 [--spark 3.5.5]]
 *   advise --request request.json --data rows.csv [--tasks N] [--log ops.jsonl] [--out decision.json]
 * </pre>
 *
 * The CSV has a header; the two request columns are read by name, an empty field or {@code null}
 * is SQL NULL. Rows are split into N contiguous input tasks (default 1).
 */
public final class Main {
  private Main() {}

  public static void main(String[] args) {
    System.exit(run(args, System.out, System.err));
  }

  /** Returns 0 on success, 1 on bad input, 2 on a usage error. */
  public static int run(String[] args, PrintStream out, PrintStream err) {
    if (args.length == 0) {
      usage(err);
      return 2;
    }
    try {
      Map<String, String> opts = options(args);
      switch (args[0]) {
        case "capabilities":
          return capabilities(opts, out);
        case "advise":
          return advise(opts, out);
        default:
          usage(err);
          return 2;
      }
    } catch (IllegalArgumentException
        | IllegalStateException
        | ClassCastException
        | IOException
        | UncheckedIOException e) {
      err.println("error: " + e);
      return 1;
    }
  }

  private static int capabilities(Map<String, String> opts, PrintStream out) {
    CapabilityRegistry registry = CapabilityRegistry.builtin();
    if (!opts.containsKey("system")) {
      List<Object> methods = new ArrayList<>(registry.methods());
      out.println(Json.pretty(Collections.singletonMap("methods", methods)));
      return 0;
    }
    if (!opts.containsKey("version")) {
      throw new IllegalArgumentException("--system needs --version");
    }
    Map<String, String> components = new LinkedHashMap<>();
    if (opts.containsKey("spark")) {
      components.put("spark", opts.get("spark"));
    }
    out.println(
        Json.pretty(
            registry.resolve(
                opts.get("system"),
                opts.get("version"),
                components,
                null,
                Collections.emptySet(),
                Collections.emptySet())));
    return 0;
  }

  private static int advise(Map<String, String> opts, PrintStream out) throws IOException {
    String requestFile = require(opts, "request");
    String dataFile = require(opts, "data");
    AdvisorRequest request =
        AdvisorRequest.fromJson(
            Json.parseObject(
                new String(Files.readAllBytes(Paths.get(requestFile)), StandardCharsets.UTF_8)));
    int tasks = Integer.parseInt(opts.getOrDefault("tasks", "1"));
    Rows rows = readCsv(Paths.get(dataFile), request);
    String logFile = opts.containsKey("log") ? opts.get("log") : request.logFile;
    try (OperationLog log =
        logFile == null ? OperationLog.inMemory() : OperationLog.toFile(Paths.get(logFile))) {
      Decision decision = LayoutAdvisor.adviseLocal(request, rows.split(tasks), log);
      String json = Json.pretty(decision.toJson());
      if (opts.containsKey("out")) {
        Files.write(Paths.get(opts.get("out")), json.getBytes(StandardCharsets.UTF_8));
        out.println(decision.chosen.id + ": " + decision.reason);
      } else {
        out.println(json);
      }
    }
    return 0;
  }

  static Rows readCsv(Path file, AdvisorRequest request) throws IOException {
    Rows rows = new Rows();
    try (BufferedReader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
      String header = reader.readLine();
      if (header == null) {
        throw new IllegalArgumentException("Empty CSV: " + file);
      }
      String[] names = header.split(",", -1);
      int ia = indexOf(names, request.column(0));
      int ib = indexOf(names, request.column(1));
      ColumnType ta = request.type(0);
      ColumnType tb = request.type(1);
      String line;
      int lineNo = 1;
      while ((line = reader.readLine()) != null) {
        lineNo++;
        if (line.isEmpty()) {
          continue;
        }
        String[] f = line.split(",", -1);
        if (f.length != names.length) {
          throw new IllegalArgumentException("Line " + lineNo + " has " + f.length + " fields");
        }
        String a = f[ia].trim();
        String b = f[ib].trim();
        boolean aNull = isNull(a);
        boolean bNull = isNull(b);
        rows.add(aNull ? 0 : ta.parsePayload(a), aNull, bNull ? 0 : tb.parsePayload(b), bNull);
      }
    }
    return rows;
  }

  private static boolean isNull(String s) {
    return s.isEmpty() || s.equalsIgnoreCase("null");
  }

  private static int indexOf(String[] names, String column) {
    for (int i = 0; i < names.length; i++) {
      if (names[i].trim().equals(column)) {
        return i;
      }
    }
    throw new IllegalArgumentException("CSV has no column '" + column + "'");
  }

  private static String require(Map<String, String> opts, String key) {
    String v = opts.get(key);
    if (v == null) {
      throw new IllegalArgumentException("missing --" + key);
    }
    return v;
  }

  private static Map<String, String> options(String[] args) {
    Map<String, String> opts = new HashMap<>();
    for (int i = 1; i < args.length; i++) {
      if (!args[i].startsWith("--") || i + 1 >= args.length) {
        throw new IllegalArgumentException("Expected --key value pairs, got: " + args[i]);
      }
      opts.put(args[i].substring(2), args[++i]);
    }
    return opts;
  }

  private static void usage(PrintStream err) {
    err.println("usage:");
    err.println("  capabilities [--system S --version V [--spark X]]");
    err.println(
        "  advise --request request.json --data rows.csv [--tasks N] [--log ops.jsonl]"
            + " [--out decision.json]");
  }

  static List<Method> methods() {
    return CapabilityRegistry.builtin().methods();
  }
}
