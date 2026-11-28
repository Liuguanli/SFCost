package io.github.liuguanli.sfcost.advisor.capability;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** A dotted numeric version; suffixes such as {@code -SNAPSHOT} or {@code -rc1} are ignored. */
public final class Version implements Comparable<Version>, Serializable {
  private static final long serialVersionUID = 1L;
  private static final Pattern NUMERIC = Pattern.compile("^v?(\\d+(?:\\.\\d+)*)");

  private final int[] parts;
  private final String text;

  private Version(int[] parts, String text) {
    this.parts = parts;
    this.text = text;
  }

  public static Version parse(String text) {
    Matcher m = NUMERIC.matcher(text.trim());
    if (!m.find()) {
      throw new IllegalArgumentException("Not a version: " + text);
    }
    String[] tokens = m.group(1).split("\\.");
    List<Integer> parts = new ArrayList<>();
    for (String token : tokens) {
      parts.add(Integer.parseInt(token));
    }
    int[] array = new int[parts.size()];
    for (int i = 0; i < array.length; i++) {
      array[i] = parts.get(i);
    }
    return new Version(array, text.trim());
  }

  @Override
  public int compareTo(Version other) {
    int n = Math.max(parts.length, other.parts.length);
    for (int i = 0; i < n; i++) {
      int x = i < parts.length ? parts[i] : 0;
      int y = i < other.parts.length ? other.parts[i] : 0;
      if (x != y) {
        return Integer.compare(x, y);
      }
    }
    return 0;
  }

  @Override
  public boolean equals(Object o) {
    return o instanceof Version && compareTo((Version) o) == 0;
  }

  @Override
  public int hashCode() {
    int n = parts.length;
    while (n > 0 && parts[n - 1] == 0) {
      n--;
    }
    int h = 1;
    for (int i = 0; i < n; i++) {
      h = 31 * h + parts[i];
    }
    return h;
  }

  @Override
  public String toString() {
    return text;
  }
}
