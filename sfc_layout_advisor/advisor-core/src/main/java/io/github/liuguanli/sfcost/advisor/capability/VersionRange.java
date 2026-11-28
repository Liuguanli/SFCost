package io.github.liuguanli.sfcost.advisor.capability;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Version constraints: a conjunction such as {@code ">=0.12.1 <2"}, {@code "=1.2.1"} or {@code "*"},
 * or a union of conjunctions joined by {@code ||}, e.g. {@code "=3.3.3 || =4.4.1"}. Constraints
 * are separated by spaces or commas; a bare version means {@code =}.
 */
public final class VersionRange implements Serializable {
  private static final long serialVersionUID = 1L;

  private final String text;
  /** One list of (operator, version) pairs per alternative. */
  private final List<List<String>> ops = new ArrayList<>();
  private final List<List<Version>> versions = new ArrayList<>();

  private VersionRange(String text) {
    this.text = text;
  }

  public static VersionRange parse(String text) {
    VersionRange range = new VersionRange(text.trim());
    String[] alternatives = text.split("\\|\\|", -1);
    for (String alternative : alternatives) {
      if (alternatives.length > 1 && alternative.trim().isEmpty()) {
        throw new IllegalArgumentException("empty alternative in version range: " + text);
      }
      List<String> ops = new ArrayList<>();
      List<Version> versions = new ArrayList<>();
      for (String token : alternative.trim().split("[\\s,]+")) {
        if (token.isEmpty() || token.equals("*")) {
          continue;
        }
        String op;
        if (token.startsWith(">=") || token.startsWith("<=")) {
          op = token.substring(0, 2);
        } else if (token.startsWith(">") || token.startsWith("<") || token.startsWith("=")) {
          op = token.substring(0, 1);
        } else {
          op = "=";
          token = "=" + token;
        }
        ops.add(op);
        versions.add(Version.parse(token.substring(op.length())));
      }
      range.ops.add(ops);
      range.versions.add(versions);
    }
    return range;
  }

  public boolean contains(Version v) {
    for (int a = 0; a < ops.size(); a++) {
      if (matches(ops.get(a), versions.get(a), v)) {
        return true;
      }
    }
    return false;
  }

  private static boolean matches(List<String> ops, List<Version> versions, Version v) {
    for (int i = 0; i < ops.size(); i++) {
      int c = v.compareTo(versions.get(i));
      boolean ok;
      switch (ops.get(i)) {
        case ">=":
          ok = c >= 0;
          break;
        case "<=":
          ok = c <= 0;
          break;
        case ">":
          ok = c > 0;
          break;
        case "<":
          ok = c < 0;
          break;
        default:
          ok = c == 0;
      }
      if (!ok) {
        return false;
      }
    }
    return true;
  }

  @Override
  public String toString() {
    return text.isEmpty() ? "*" : text;
  }
}
