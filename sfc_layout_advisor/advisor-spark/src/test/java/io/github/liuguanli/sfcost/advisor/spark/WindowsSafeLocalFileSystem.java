package io.github.liuguanli.sfcost.advisor.spark;

import java.io.File;
import java.io.IOException;
import java.net.URI;
import org.apache.hadoop.fs.FSDataInputStream;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.RawLocalFileSystem;

/**
 * Windows-safe {@link LocalFileSystem} shim for Apache Hudi 1.2.x {@code InLineFileSystem}, which
 * rewrites {@code file:///C:/...} into {@code file://C:\...} (placing the Windows drive letter in
 * the URI authority) when reading MOR metadata {@code .log} blocks on Windows.
 */
public class WindowsSafeLocalFileSystem extends LocalFileSystem {
  public WindowsSafeLocalFileSystem() {
    super(new WindowsSafeRawLocalFileSystem());
  }

  static Path normalizeWindowsFileUri(Path p) {
    if (p == null) {
      return null;
    }
    URI u = p.toUri();
    String auth = u.getAuthority();
    if ("file".equalsIgnoreCase(u.getScheme())
        && auth != null
        && auth.length() == 2
        && Character.isLetter(auth.charAt(0))
        && auth.charAt(1) == ':') {
      String uPath = u.getPath() == null ? "" : u.getPath().replace('\\', '/');
      if (!uPath.startsWith("/")) {
        uPath = "/" + uPath;
      }
      return new Path("file", null, "/" + auth + uPath);
    }
    String s = p.toString();
    if (s.length() >= 9
        && s.regionMatches(true, 0, "file://", 0, 7)
        && Character.isLetter(s.charAt(7))
        && s.charAt(8) == ':') {
      return new Path("file:///" + s.substring(7).replace('\\', '/'));
    }
    return p;
  }

  @Override
  protected void checkPath(Path path) {
    super.checkPath(normalizeWindowsFileUri(path));
  }

  @Override
  public File pathToFile(Path path) {
    return super.pathToFile(normalizeWindowsFileUri(path));
  }

  @Override
  public FSDataInputStream open(Path f, int bufferSize) throws IOException {
    return super.open(normalizeWindowsFileUri(f), bufferSize);
  }

  @Override
  public FileStatus getFileStatus(Path f) throws IOException {
    return super.getFileStatus(normalizeWindowsFileUri(f));
  }

  @Override
  public boolean exists(Path f) throws IOException {
    return super.exists(normalizeWindowsFileUri(f));
  }

  public static class WindowsSafeRawLocalFileSystem extends RawLocalFileSystem {
    @Override
    protected void checkPath(Path path) {
      super.checkPath(normalizeWindowsFileUri(path));
    }

    @Override
    public File pathToFile(Path path) {
      return super.pathToFile(normalizeWindowsFileUri(path));
    }

    @Override
    public FSDataInputStream open(Path f, int bufferSize) throws IOException {
      return super.open(normalizeWindowsFileUri(f), bufferSize);
    }

    @Override
    public FileStatus getFileStatus(Path f) throws IOException {
      return super.getFileStatus(normalizeWindowsFileUri(f));
    }
  }
}
