package io.github.liuguanli.sfcost.advisor.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class MainTest {
  private final ByteArrayOutputStream out = new ByteArrayOutputStream();
  private final ByteArrayOutputStream err = new ByteArrayOutputStream();

  private int run(String... args) {
    out.reset();
    err.reset();
    return Main.run(
        args,
        new PrintStream(out, true),
        new PrintStream(err, true));
  }

  private String out() {
    return new String(out.toByteArray(), StandardCharsets.UTF_8);
  }

  private String err() {
    return new String(err.toByteArray(), StandardCharsets.UTF_8);
  }

  @Test
  void listsAndResolvesCapabilities() {
    assertEquals(0, run("capabilities"));
    assertEquals(15, ((List<?>) ((Map<?, ?>) Json.parse(out())).get("methods")).size());
    assertEquals(0, run("capabilities", "--system", "iceberg", "--version", "1.12.0", "--spark", "3.5.5"));
    Map<?, ?> r = (Map<?, ?>) Json.parse(out());
    assertEquals(
        "needs spark >=4.1, have 3.5.5",
        ((Map<?, ?>) r.get("excluded")).get("iceberg.rewrite.hilbert"));
    assertEquals(1, run("capabilities", "--system", "iceberg"));
    assertTrue(err().contains("--version"), err());
  }

  @Test
  void rejectsBadUsage() {
    assertEquals(2, run());
    assertEquals(2, run("nope"));
    assertEquals(1, run("advise", "--request"));
    assertEquals(1, run("advise", "--data", "x.csv"));
    assertTrue(err().contains("missing --request"), err());
    assertEquals(1, run("advise", "--request", "/does/not/exist.json", "--data", "x.csv"));
  }

  @Test
  void advisesFromFiles(@TempDir Path dir) throws Exception {
    Path request = dir.resolve("request.json");
    Files.write(
        request,
        ("{\"system\": \"delta\", \"systemVersion\": \"3.3.3\", \"table\": \"db.t\","
                + " \"columns\": [{\"name\": \"u\", \"type\": \"bigint\"}, {\"name\": \"v\", \"type\": \"double\"}],"
                + " \"workload\": [\"u >= 10 AND u < 20\", {\"weight\": 2, \"where\": \"v > 40\"}],"
                + " \"writer\": {\"tasks\": 4, \"rowsPerFile\": 0, \"rowsPerRowGroup\": 25,"
                + " \"unitLevel\": \"ROW_GROUP\", \"rowsExact\": true},"
                + " \"tableBytes\": 40000, \"selection\": {\"minImprovement\": 0}}")
            .getBytes(StandardCharsets.UTF_8));
    Path data = dir.resolve("rows.csv");
    StringBuilder csv = new StringBuilder("id,v,u\n");
    Random r = new Random(9);
    for (int i = 0; i < 400; i++) {
      String v = i % 50 == 0 ? "NULL" : Double.toString(r.nextInt(500) / 10.0);
      String u = i % 77 == 0 ? "" : Integer.toString(r.nextInt(100));
      csv.append(i).append(',').append(v).append(',').append(u).append('\n');
    }
    Files.write(data, csv.toString().getBytes(StandardCharsets.UTF_8));
    Path decision = dir.resolve("decision.json");
    Path log = dir.resolve("ops.jsonl");
    assertEquals(
        0,
        run(
            "advise", "--request", request.toString(), "--data", data.toString(), "--tasks", "3",
            "--log", log.toString(), "--out", decision.toString()),
        err());
    Map<?, ?> d = (Map<?, ?>) Json.parse(new String(Files.readAllBytes(decision), StandardCharsets.UTF_8));
    String chosen = d.get("chosen").toString();
    assertTrue(out().startsWith(chosen + ": "), out());
    assertTrue(chosen.startsWith("delta."), chosen);
    assertEquals(chosen, ((Map<?, ?>) d.get("record")).get("sfc.layout.candidate"));
    List<String> lines = Files.readAllLines(log, StandardCharsets.UTF_8);
    assertTrue(lines.get(0).contains("\"event\":\"session.open\""), lines.get(0));
    assertTrue(lines.get(lines.size() - 1).contains("\"event\":\"emit\""));
    Map<?, ?> stats = (Map<?, ?>) d.get("stats");
    assertEquals(400L, stats.get("rows"));
    assertEquals(3L, stats.get("inputTasks"));

    Path bad = dir.resolve("bad.csv");
    Files.write(bad, "id,v\n1,2\n".getBytes(StandardCharsets.UTF_8));
    assertEquals(1, run("advise", "--request", request.toString(), "--data", bad.toString()));
    assertTrue(err().contains("no column 'u'"), err());
  }
}
