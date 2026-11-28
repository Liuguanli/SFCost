package io.github.liuguanli.sfcost.advisor.log;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Clock;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * Append-only operation log, one JSON object per line: {@code {"ts", "seq", "session", "event",
 * ...}}. Every step of an advice session (capability resolution, planning, scoring, decision,
 * emitted configuration, applied record) is logged, so a decision can be audited and replayed.
 */
public final class OperationLog implements AutoCloseable {
  /** Receives complete JSON lines. */
  public interface Sink extends AutoCloseable {
    void write(String line);

    @Override
    default void close() {}
  }

  private final String session;
  private final Clock clock;
  private final List<Sink> sinks;
  private final List<String> memory = new ArrayList<>();
  private long seq;

  public OperationLog(String session, Clock clock, List<Sink> sinks) {
    this.session = session;
    this.clock = clock;
    this.sinks = new ArrayList<>(sinks);
  }

  /** Keeps the lines in memory only ({@link #lines()}). */
  public static OperationLog inMemory() {
    return new OperationLog(UUID.randomUUID().toString(), Clock.systemUTC(), new ArrayList<>());
  }

  /** Keeps the lines in memory and appends them to {@code file}. */
  public static OperationLog toFile(Path file) {
    OperationLog log = inMemory();
    log.sinks.add(fileSink(file));
    return log;
  }

  public static Sink fileSink(Path file) {
    try {
      Path parent = file.toAbsolutePath().getParent();
      if (parent != null) {
        Files.createDirectories(parent);
      }
      BufferedWriter writer =
          Files.newBufferedWriter(
              file,
              StandardCharsets.UTF_8,
              StandardOpenOption.CREATE,
              StandardOpenOption.APPEND);
      return new Sink() {
        @Override
        public void write(String line) {
          try {
            writer.write(line);
            writer.newLine();
            writer.flush();
          } catch (IOException e) {
            throw new UncheckedIOException(e);
          }
        }

        @Override
        public void close() {
          try {
            writer.close();
          } catch (IOException e) {
            throw new UncheckedIOException(e);
          }
        }
      };
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  public OperationLog addSink(Sink sink) {
    synchronized (this) {
      sinks.add(sink);
    }
    return this;
  }

  public String session() {
    return session;
  }

  /** Logs one event and returns the logged object. */
  public synchronized Map<String, Object> event(String name, Map<String, ?> fields) {
    Map<String, Object> line = new LinkedHashMap<>();
    line.put("ts", clock.instant().toString());
    line.put("seq", ++seq);
    line.put("session", session);
    line.put("event", name);
    if (fields != null) {
      line.putAll(fields);
    }
    String text = Json.write(line);
    memory.add(text);
    for (Sink sink : sinks) {
      sink.write(text);
    }
    return line;
  }

  /** Convenience: {@code event(name, k1, v1, k2, v2, ...)}. */
  public Map<String, Object> event(String name, Object... keyValues) {
    if (keyValues.length % 2 != 0) {
      throw new IllegalArgumentException("Key/value pairs expected");
    }
    Map<String, Object> fields = new LinkedHashMap<>();
    for (int i = 0; i < keyValues.length; i += 2) {
      fields.put(keyValues[i].toString(), keyValues[i + 1]);
    }
    return event(name, fields);
  }

  public synchronized List<String> lines() {
    return Collections.unmodifiableList(new ArrayList<>(memory));
  }

  @Override
  public synchronized void close() {
    for (Sink sink : sinks) {
      try {
        sink.close();
      } catch (Exception e) {
        throw new IllegalStateException("Could not close log sink", e);
      }
    }
    sinks.clear();
  }
}
