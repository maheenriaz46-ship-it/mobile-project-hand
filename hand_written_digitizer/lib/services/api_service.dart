import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';
import 'package:image_picker/image_picker.dart';
import 'package:shared_preferences/shared_preferences.dart';

class ApiService {
  static const _configuredBaseUrl = String.fromEnvironment(
    'DIGITIZER_API_BASE_URL',
  );

  static String get baseUrl {
    if (_configuredBaseUrl.isNotEmpty) return _configuredBaseUrl;
    if (kIsWeb) return 'http://127.0.0.1:8000';
    if (defaultTargetPlatform == TargetPlatform.android) {
      return 'http://10.0.2.2:8000';
    }
    return 'http://127.0.0.1:8000';
  }

  static bool get usesFirebaseBackend => _configuredBaseUrl.isNotEmpty;
  static String get storageLabel =>
      usesFirebaseBackend ? 'Firebase Storage' : 'Cloudinary';

  static Future<String?> getToken() async {
    final prefs = await SharedPreferences.getInstance();
    final tokenBackend = prefs.getString('auth_backend_url');
    final storedToken = prefs.getString('auth_token');
    if (storedToken != null &&
        ((tokenBackend != null && tokenBackend != baseUrl) ||
            (usesFirebaseBackend && tokenBackend == null))) {
      await clearToken();
      return null;
    }
    final token = storedToken;
    final refreshToken = prefs.getString('refresh_token');
    final expiresAt = prefs.getInt('auth_token_expires_at');
    if (token == null ||
        refreshToken == null ||
        expiresAt == null ||
        DateTime.now().millisecondsSinceEpoch < expiresAt - 60000) {
      return token;
    }

    try {
      final response = await http.post(
        Uri.parse('$baseUrl/auth/refresh'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'refresh_token': refreshToken}),
      );
      if (response.statusCode == 200) {
        final data = jsonDecode(response.body) as Map<String, dynamic>;
        final newToken = data['access_token']?.toString();
        final newRefreshToken = data['refresh_token']?.toString();
        final expiresIn = int.tryParse(data['expires_in']?.toString() ?? '');
        if (newToken != null && newRefreshToken != null && expiresIn != null) {
          await saveToken(
            newToken,
            refreshToken: newRefreshToken,
            expiresIn: expiresIn,
          );
          return newToken;
        }
      } else if (response.statusCode == 400 || response.statusCode == 401) {
        await clearToken();
        return null;
      }
    } catch (e) {
      debugPrint('Firebase token refresh failed: $e');
    }
    return token;
  }

  static Future<void> saveToken(
    String token, {
    String? refreshToken,
    int? expiresIn,
  }) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('auth_token', token);
    await prefs.setString('auth_backend_url', baseUrl);
    if (refreshToken != null && expiresIn != null) {
      await prefs.setString('refresh_token', refreshToken);
      await prefs.setInt(
        'auth_token_expires_at',
        DateTime.now().millisecondsSinceEpoch + expiresIn * 1000,
      );
    } else {
      await prefs.remove('refresh_token');
      await prefs.remove('auth_token_expires_at');
    }
  }

  static Future<void> clearToken() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove('auth_token');
    await prefs.remove('auth_backend_url');
    await prefs.remove('refresh_token');
    await prefs.remove('auth_token_expires_at');
    await prefs.remove('user_name');
    await prefs.remove('user_email');
  }

  static Future<void> saveUserInfo(String name, String email) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('user_name', name);
    await prefs.setString('user_email', email);
  }

  static Future<Map<String, String>> getUserInfo() async {
    final prefs = await SharedPreferences.getInstance();
    return {
      'name': prefs.getString('user_name') ?? 'User',
      'email': prefs.getString('user_email') ?? '',
    };
  }

  // POST /auth/signup
  static Future<Map<String, dynamic>> signUp(
    String fullName,
    String email,
    String password,
  ) async {
    try {
      final response = await http.post(
        Uri.parse('$baseUrl/auth/signup'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({
          'full_name': fullName,
          'email': email,
          'password': password,
        }),
      );

      final data = jsonDecode(response.body);
      if (response.statusCode == 201) {
        return {'success': true, 'data': data};
      } else {
        return {
          'success': false,
          'error': data['detail'] ?? 'Registration failed',
        };
      }
    } catch (e) {
      return {'success': false, 'error': 'Connection error: $e'};
    }
  }

  // POST /auth/signin
  static Future<Map<String, dynamic>> signIn(
    String email,
    String password,
  ) async {
    try {
      final response = await http.post(
        Uri.parse('$baseUrl/auth/signin'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'email': email, 'password': password}),
      );

      final data = jsonDecode(response.body);
      if (response.statusCode == 200) {
        final token = data['access_token'];
        final user = data['user'];
        await saveToken(
          token,
          refreshToken: data['refresh_token']?.toString(),
          expiresIn: int.tryParse(data['expires_in']?.toString() ?? ''),
        );
        await saveUserInfo(user['full_name'] ?? '', user['email']);
        return {'success': true};
      } else {
        return {
          'success': false,
          'error': data['detail'] ?? 'Invalid credentials',
        };
      }
    } catch (e) {
      return {'success': false, 'error': 'Connection error: $e'};
    }
  }

  // POST /upload
  static Future<Map<String, dynamic>> uploadImage(XFile imageFile) async {
    try {
      final token = await getToken();
      if (token == null) {
        return {
          'success': false,
          'error': 'Session expired. Please sign in again.',
        };
      }

      if (kIsWeb) {
        final bytes = await imageFile.readAsBytes();
        final extension = imageFile.name.split('.').last.toLowerCase();
        final mimeSubType = {
          'png': 'png',
          'gif': 'gif',
          'jpg': 'jpeg',
          'jpeg': 'jpeg',
          'bmp': 'bmp',
          'webp': 'webp',
          'heic': 'heic',
          'heif': 'heif',
        }[extension] ??
            (imageFile.mimeType?.startsWith('image/') == true
                ? imageFile.mimeType!.substring(6)
                : 'jpeg');
        final response = await http.post(
          Uri.parse('$baseUrl/upload/base64'),
          headers: {
            'Authorization': 'Bearer $token',
            'Content-Type': 'application/json',
          },
          body: jsonEncode({
            'filename': imageFile.name,
            'content_type': 'image/$mimeSubType',
            'data': base64Encode(bytes),
          }),
        );
        final data = jsonDecode(response.body);
        if (response.statusCode == 201) {
          return {'success': true, 'data': data};
        }
        return {'success': false, 'error': data['detail'] ?? 'Upload failed'};
      }

      var request = http.MultipartRequest('POST', Uri.parse('$baseUrl/upload'));
      request.headers['Authorization'] = 'Bearer $token';

      final extension = imageFile.name.split('.').last.toLowerCase();
      final mimeSubType = {
        'png': 'png',
        'gif': 'gif',
        'jpg': 'jpeg',
        'jpeg': 'jpeg',
        'bmp': 'bmp',
        'webp': 'webp',
        'heic': 'heic',
        'heif': 'heif',
      }[extension] ??
          (imageFile.mimeType?.startsWith('image/') == true
              ? imageFile.mimeType!.substring(6)
              : 'jpeg');
      request.files.add(
        http.MultipartFile.fromBytes(
          'file',
          await imageFile.readAsBytes(),
          filename: imageFile.name,
          contentType: MediaType('image', mimeSubType),
        ),
      );

      var streamedResponse = await request.send();
      var response = await http.Response.fromStream(streamedResponse);

      final data = jsonDecode(response.body);
      if (response.statusCode == 201) {
        return {'success': true, 'data': data};
      } else {
        return {'success': false, 'error': data['detail'] ?? 'Upload failed'};
      }
    } catch (e) {
      return {'success': false, 'error': 'Connection error: $e'};
    }
  }

  // GET /history
  static Future<List<dynamic>> fetchHistory() async {
    try {
      final token = await getToken();
      if (token == null) {
        return [];
      }

      final response = await http.get(
        Uri.parse('$baseUrl/history'),
        headers: {'Authorization': 'Bearer $token'},
      );

      if (response.statusCode == 200) {
        return jsonDecode(response.body) as List<dynamic>;
      } else {
        return [];
      }
    } catch (e) {
      return [];
    }
  }

  // DELETE /history/{id}
  static Future<Map<String, dynamic>> deleteDocument(String docId) async {
    try {
      final token = await getToken();
      if (token == null) {
        return {
          'success': false,
          'error': 'Session expired. Please sign in again.',
        };
      }

      final response = await http.delete(
        Uri.parse('$baseUrl/history/$docId'),
        headers: {'Authorization': 'Bearer $token'},
      );

      if (response.statusCode == 204) {
        return {'success': true};
      }

      var message = 'Could not delete document';
      if (response.body.isNotEmpty) {
        final data = jsonDecode(response.body) as Map<String, dynamic>;
        message = data['detail']?.toString() ?? message;
      }
      return {'success': false, 'error': message};
    } catch (e) {
      return {'success': false, 'error': 'Connection error: $e'};
    }
  }

  // GET /history/{id}/export/{format}
  static Future<List<int>?> downloadExportFile(
    String docId,
    String format,
  ) async {
    final token = await getToken();
    if (token == null) {
      throw Exception('Please sign in again to download this document.');
    }

    final response = await http.get(
      Uri.parse('$baseUrl/history/$docId/export/$format'),
      headers: {'Authorization': 'Bearer $token'},
    );

    if (response.statusCode == 200) {
      return response.bodyBytes;
    }

    var message = 'Download failed (${response.statusCode})';
    if (response.body.isNotEmpty) {
      try {
        final data = jsonDecode(response.body) as Map<String, dynamic>;
        message = data['detail']?.toString() ?? message;
      } on FormatException {
        // Keep the HTTP status message when the server response is not JSON.
      }
    }
    throw Exception(message);
  }
}
