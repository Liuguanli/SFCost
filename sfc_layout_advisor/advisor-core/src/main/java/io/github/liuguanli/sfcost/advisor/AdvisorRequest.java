package io.github.liuguanli.sfcost.advisor;

import io.github.liuguanli.sfcost.advisor.capability.CapabilityRegistry;
import io.github.liuguanli.sfcost.advisor.capability.Method;
import io.github.liuguanli.sfcost.advisor.capability.Phase;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** Input of an advice session. Build with {@link #builder()} or {@link #fromJson(Map)}. */
public final class AdvisorRequest implements Serializable, Json.JsonValue {
  private static final long serialVersionUID = 1L;

  public final String system;
  public final String systemVersion;
  /** Other component versions, e.g. {@code spark}. */
  public final Map<String, String> components;
  public final String table;
  public final String catalog;
  public final Workload workload;
  /** Requested phase, or null for both. */
  public final Phase phase;
  public final WriterSpec writer;
  public final Map<String, WriterSpec> writerOverrides;
  /** Positions of the two columns in the written schema (Hudi curve order), or null. */
  public final int[] hudiSchemaPositions;
  /** {@code hoodie.allow.operation.metadata.field}: clustering then sorts one more meta column. */
  public final boolean hudiOperationMetadataField;
  public final int deltaRangeIdMax;
  public final int deltaSampleSizePerPartition;
  /** Total data bytes of the table, or null; used to pin the output file count. */
  public final Long tableBytes;
  public final int sampleSize;
  public final int maxBlocks;
  public final long seed;
  public final double minImprovement;
  public final Set<String> allow;
  public final Set<String> deny;
  public final List<Method> extraMethods;
  public final String logFile;

  private AdvisorRequest(Builder b) {
    if (b.system == null || b.systemVersion == null) {
      throw new IllegalArgumentException("system and systemVersion are required");
    }
    if (b.workload == null) {
      throw new IllegalArgumentException("A workload is required");
    }
    this.system = b.system.toLowerCase(Locale.ROOT);
    this.systemVersion = b.systemVersion;
    this.components = Collections.unmodifiableMap(new LinkedHashMap<>(b.components));
    this.table = b.table;
    this.catalog = b.catalog;
    this.workload = b.workload;
    this.phase = b.phase;
    this.writer = b.writer;
    this.writerOverrides = Collections.unmodifiableMap(new LinkedHashMap<>(b.writerOverrides));
    this.hudiSchemaPositions = b.hudiSchemaPositions == null ? null : b.hudiSchemaPositions.clone();
    this.hudiOperationMetadataField = b.hudiOperationMetadataField;
    this.deltaRangeIdMax = b.deltaRangeIdMax;
    this.deltaSampleSizePerPartition = b.deltaSampleSizePerPartition;
    this.tableBytes = b.tableBytes;
    this.sampleSize = b.sampleSize;
    this.maxBlocks = b.maxBlocks;
    this.seed = b.seed;
    this.minImprovement = b.minImprovement;
    this.allow = Collections.unmodifiableSet(new LinkedHashSet<>(b.allow));
    this.deny = Collections.unmodifiableSet(new LinkedHashSet<>(b.deny));
    this.extraMethods = Collections.unmodifiableList(new ArrayList<>(b.extraMethods));
    this.logFile = b.logFile;
  }

  public static Builder builder() {
    return new Builder();
  }

  public WriterSpec writerFor(String methodId) {
    WriterSpec spec = writerOverrides.get(methodId);
    return spec == null ? writer : spec;
  }

  public String column(int i) {
    return workload.column(i);
  }

  public ColumnType type(int i) {
    return workload.type(i);
  }

  public static final class Builder {
    private String system;
    private String systemVersion;
    private final Map<String, String> components = new LinkedHashMap<>();
    private String table = "t";
    private String catalog;
    private Workload workload;
    private Phase phase;
    private WriterSpec writer = new WriterSpec(1, 0, 0, UnitLevel.ROW_GROUP, false);
    private final Map<String, WriterSpec> writerOverrides = new LinkedHashMap<>();
    private int[] hudiSchemaPositions;
    private boolean hudiOperationMetadataField;
    private int deltaRangeIdMax = 1000;
    private int deltaSampleSizePerPartition = 100;
    private Long tableBytes;
    private int sampleSize = 100_000;
    private int maxBlocks = 16_384;
    private long seed = 42;
    private double minImprovement = 0.05;
    private final Set<String> allow = new LinkedHashSet<>();
    private final Set<String> deny = new LinkedHashSet<>();
    private final List<Method> extraMethods = new ArrayList<>();
    private String logFile;

    public Builder system(String system, String version) {
      this.system = system;
      this.systemVersion = version;
      return this;
    }

    public Builder component(String name, String version) {
      components.put(name.toLowerCase(Locale.ROOT), version);
      return this;
    }

    public Builder sparkVersion(String version) {
      return component("spark", version);
    }

    public Builder table(String table) {
      this.table = table;
      return this;
    }

    public Builder catalog(String catalog) {
      this.catalog = catalog;
      return this;
    }

    public Builder workload(Workload workload) {
      this.workload = workload;
      return this;
    }

    public Builder phase(Phase phase) {
      this.phase = phase;
      return this;
    }

    public Builder writer(WriterSpec writer) {
      this.writer = writer;
      return this;
    }

    public Builder writerOverride(String methodId, WriterSpec writer) {
      writerOverrides.put(methodId, writer);
      return this;
    }

    /**
     * 0-based positions of the two layout columns among the table's data columns (Hudi meta
     * columns excluded); Hudi orders its curves by them.
     */
    public Builder hudi(int[] schemaPositions) {
      this.hudiSchemaPositions = schemaPositions == null ? null : schemaPositions.clone();
      return this;
    }

    /** Set when the table uses {@code hoodie.allow.operation.metadata.field=true}. */
    public Builder hudiOperationMetadataField(boolean enabled) {
      this.hudiOperationMetadataField = enabled;
      return this;
    }

    public Builder delta(int rangeIdMax, int sampleSizePerPartition) {
      this.deltaRangeIdMax = rangeIdMax;
      this.deltaSampleSizePerPartition = sampleSizePerPartition;
      return this;
    }

    public Builder tableBytes(Long bytes) {
      this.tableBytes = bytes;
      return this;
    }

    public Builder sketch(int sampleSize, int maxBlocks, long seed) {
      if (sampleSize < 1 || maxBlocks < 1) {
        throw new IllegalArgumentException("sampleSize and maxBlocks must be >= 1");
      }
      this.sampleSize = sampleSize;
      this.maxBlocks = maxBlocks;
      this.seed = seed;
      return this;
    }

    public Builder minImprovement(double fraction) {
      this.minImprovement = fraction;
      return this;
    }

    public Builder allow(String methodId) {
      allow.add(methodId);
      return this;
    }

    public Builder deny(String methodId) {
      deny.add(methodId);
      return this;
    }

    public Builder method(Method method) {
      extraMethods.add(method);
      return this;
    }

    public Builder logFile(String file) {
      this.logFile = file;
      return this;
    }

    public AdvisorRequest build() {
      return new AdvisorRequest(this);
    }
  }

  /** Parses the JSON request format documented in the README. */
  public static AdvisorRequest fromJson(Map<?, ?> m) {
    Builder b = builder();
    b.system(str(m, "system", null), str(m, "systemVersion", null));
    if (m.get("sparkVersion") != null) {
      b.sparkVersion(m.get("sparkVersion").toString());
    }
    Map<?, ?> comps = map(m, "components");
    comps.forEach((k, v) -> b.component(k.toString(), v.toString()));
    b.table(str(m, "table", "t"));
    b.catalog(str(m, "catalog", null));
    Object cols = m.get("columns");
    if (!(cols instanceof List) || ((List<?>) cols).size() != 2) {
      throw new IllegalArgumentException("'columns' must list exactly two {name, type} objects");
    }
    String[] names = new String[2];
    ColumnType[] types = new ColumnType[2];
    for (int i = 0; i < 2; i++) {
      Map<?, ?> c = (Map<?, ?>) ((List<?>) cols).get(i);
      names[i] = c.get("name").toString();
      types[i] = ColumnType.parse(c.get("type").toString());
    }
    if (m.get("workload") != null) {
      b.workload(Workload.fromJson(m.get("workload"), names, types));
    } else if (m.get("workloadText") != null) {
      b.workload(Workload.parseText(m.get("workloadText").toString(), names, types));
    } else {
      throw new IllegalArgumentException("Request needs 'workload' or 'workloadText'");
    }
    String phase = str(m, "phase", "ANY").toUpperCase(Locale.ROOT);
    b.phase(phase.equals("ANY") ? null : Phase.valueOf(phase));
    if (m.get("writer") instanceof Map) {
      b.writer(WriterSpec.fromJson((Map<?, ?>) m.get("writer")));
    }
    map(m, "writerOverrides").forEach((k, v) -> b.writerOverride(k.toString(), WriterSpec.fromJson((Map<?, ?>) v)));
    Map<?, ?> hudi = map(m, "hudi");
    int[] positions = null;
    if (hudi.get("schemaPositions") instanceof List) {
      List<?> p = (List<?>) hudi.get("schemaPositions");
      positions = new int[] {((Number) p.get(0)).intValue(), ((Number) p.get(1)).intValue()};
    }
    b.hudi(positions);
    b.hudiOperationMetadataField(Boolean.TRUE.equals(hudi.get("allowOperationMetadataField")));
    Map<?, ?> delta = map(m, "delta");
    b.delta(num(delta, "rangeIdMax", 1000).intValue(), num(delta, "sampleSizePerPartition", 100).intValue());
    if (m.get("tableBytes") != null) {
      b.tableBytes(((Number) m.get("tableBytes")).longValue());
    }
    Map<?, ?> sketch = map(m, "sketch");
    b.sketch(
        num(sketch, "sampleSize", 100_000).intValue(),
        num(sketch, "maxBlocks", 16_384).intValue(),
        num(sketch, "seed", 42).longValue());
    Map<?, ?> selection = map(m, "selection");
    b.minImprovement(num(selection, "minImprovement", 0.05).doubleValue());
    for (Object id : list(selection, "allow")) {
      b.allow(id.toString());
    }
    for (Object id : list(selection, "deny")) {
      b.deny(id.toString());
    }
    if (m.get("capabilities") != null) {
      for (Method method : CapabilityRegistry.parseMethods(m.get("capabilities"))) {
        b.method(method);
      }
    }
    Map<?, ?> log = map(m, "log");
    if (log.get("file") != null) {
      b.logFile(log.get("file").toString());
    }
    return b.build();
  }

  private static String str(Map<?, ?> m, String key, String dflt) {
    Object v = m.get(key);
    return v == null ? dflt : v.toString();
  }

  private static Number num(Map<?, ?> m, String key, Number dflt) {
    Object v = m.get(key);
    return v == null ? dflt : (Number) v;
  }

  private static Map<?, ?> map(Map<?, ?> m, String key) {
    Object v = m.get(key);
    return v instanceof Map ? (Map<?, ?>) v : Collections.emptyMap();
  }

  private static List<?> list(Map<?, ?> m, String key) {
    Object v = m.get(key);
    return v instanceof List ? (List<?>) v : Collections.emptyList();
  }

  @Override
  public Object toJson() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("system", system);
    m.put("systemVersion", systemVersion);
    m.put("components", components);
    m.put("table", table);
    if (catalog != null) {
      m.put("catalog", catalog);
    }
    List<Object> cols = new ArrayList<>();
    for (int i = 0; i < 2; i++) {
      Map<String, Object> c = new LinkedHashMap<>();
      c.put("name", workload.column(i));
      c.put("type", workload.type(i).name());
      cols.add(c);
    }
    m.put("columns", cols);
    m.put("workload", workload.toJson());
    m.put("phase", phase == null ? "ANY" : phase.name());
    m.put("writer", writer);
    if (!writerOverrides.isEmpty()) {
      m.put("writerOverrides", writerOverrides);
    }
    Map<String, Object> hudi = new LinkedHashMap<>();
    if (hudiSchemaPositions != null) {
      List<Object> p = new ArrayList<>();
      p.add(hudiSchemaPositions[0]);
      p.add(hudiSchemaPositions[1]);
      hudi.put("schemaPositions", p);
    }
    hudi.put("allowOperationMetadataField", hudiOperationMetadataField);
    m.put("hudi", hudi);
    Map<String, Object> delta = new LinkedHashMap<>();
    delta.put("rangeIdMax", deltaRangeIdMax);
    delta.put("sampleSizePerPartition", deltaSampleSizePerPartition);
    m.put("delta", delta);
    if (tableBytes != null) {
      m.put("tableBytes", tableBytes);
    }
    Map<String, Object> sketch = new LinkedHashMap<>();
    sketch.put("sampleSize", sampleSize);
    sketch.put("maxBlocks", maxBlocks);
    sketch.put("seed", seed);
    m.put("sketch", sketch);
    Map<String, Object> selection = new LinkedHashMap<>();
    selection.put("minImprovement", minImprovement);
    selection.put("allow", new ArrayList<>(allow));
    selection.put("deny", new ArrayList<>(deny));
    m.put("selection", selection);
    if (!extraMethods.isEmpty()) {
      m.put("capabilities", Collections.singletonMap("methods", extraMethods));
    }
    if (logFile != null) {
      m.put("log", Collections.singletonMap("file", logFile));
    }
    return m;
  }
}
