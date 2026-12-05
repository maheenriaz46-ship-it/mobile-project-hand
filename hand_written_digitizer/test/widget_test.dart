// This is a basic Flutter widget test.
//
// To perform an interaction with a widget in your test, use the WidgetTester
// utility in the flutter_test package. For example, you can send tap and scroll
// gestures. You can also use WidgetTester to find child widgets in the widget
// tree, read text, and verify that the values of widget properties are correct.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:hand_written_digitizer/main.dart';
import 'package:hand_written_digitizer/views/home/home_view.dart';

void main() {
  testWidgets('App builds on the sign-in route', (WidgetTester tester) async {
    await tester.pumpWidget(
      const ProviderScope(
        child: MyApp(initialLocation: '/signIn'),
      ),
    );

    expect(find.byType(MyApp), findsOneWidget);
  });

  testWidgets('Back from a root completion route returns home', (
    WidgetTester tester,
  ) async {
    SharedPreferences.setMockInitialValues({});
    await tester.pumpWidget(
      const ProviderScope(
        child: MyApp(initialLocation: '/complete'),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.byIcon(Icons.arrow_back_rounded));
    await tester.pumpAndSettle();

    expect(find.byType(HomeView), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
