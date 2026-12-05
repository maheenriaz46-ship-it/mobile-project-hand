import 'file_download_stub.dart'
    if (dart.library.html) 'file_download_web.dart' as platform;

void downloadFile(String fileName, List<int> bytes) {
  platform.downloadFile(fileName, bytes);
}
