import XCTest

/// Tours every tab on demo sound, sends a chat message and keeps a screenshot of each screen, so the app can be
/// reviewed from CI (the `ui-screenshots` artifact). Fails when a screen doesn't open or chat doesn't work.
final class AudioTourUITests: XCTestCase {
    private var app: XCUIApplication!

    override func setUp() {
        continueAfterFailure = false
    }

    @MainActor
    func testTourEveryTabAndChat() {
        launch()

        // Live: the picture fills in and the readout finds the demo's tone or hum.
        let readout = app.descendants(matching: .any)["live.readout"]
        XCTAssertTrue(readout.waitForExistence(timeout: 10))
        wait(for: readout, toSatisfy: "label CONTAINS 'Hz'", timeout: 20)
        sleep(4)
        keep("01-live")

        // Chat: the demo's pretend sender arrives, then my message goes out and comes back.
        tab("Chat")
        let incoming = app.descendants(matching: .any).matching(identifier: "chat.bubble.other").firstMatch
        XCTAssertTrue(incoming.waitForExistence(timeout: 45), "No incoming message was decoded")
        XCTAssertTrue(incoming.label.contains("Hello from the PC"), incoming.label)
        let field = app.textFields["chat.field"]
        tap(field)
        field.typeText("Hello from the iPhone")
        keep("02-chat-typing")
        tap(app.buttons["chat.send"])
        let mine = app.descendants(matching: .any).matching(identifier: "chat.bubble.mine").firstMatch
        XCTAssertTrue(mine.waitForExistence(timeout: 20), "My message did not appear")
        keep("03-chat-sending")
        wait(for: mine, toSatisfy: "label CONTAINS 'Heard back'", timeout: 60)
        dismissKeyboard()
        keep("04-chat-heard-back")

        // The pretend sender's next message comes in: a placeholder at the bottom of the log says who is sending
        // and how long is left, then the message replaces it. Its Far messages stay on air for 19-24 s, and the
        // demo sends one at least every 70 s or so.
        let others = app.descendants(matching: .any).matching(identifier: "chat.bubble.other")
        let coming = app.descendants(matching: .any).matching(identifier: "chat.incoming")
            .matching(NSPredicate(format: "label CONTAINS 'is sending' AND label CONTAINS 's left'")).firstMatch
        let before = others.count
        XCTAssertTrue(coming.waitForExistence(timeout: 120), "No incoming placeholder showed")
        keep("04b-chat-incoming")
        let placeholders = app.descendants(matching: .any).matching(identifier: "chat.incoming").firstMatch
        XCTAssertTrue(placeholders.waitForNonExistence(timeout: 40), "The placeholder stayed")
        XCTAssertGreaterThan(others.count, before, "The placeholder went without its message")

        tap(app.buttons["chat.settings"])
        XCTAssertTrue(app.buttons["chat.settings.done"].waitForExistence(timeout: 10))
        keep("05-chat-settings")
        tap(app.buttons["chat.settings.done"])
        dismissKeyboard()

        // Tone: play, see it on Live, stop.
        tab("Tone")
        XCTAssertTrue(app.buttons["tone.play"].waitForExistence(timeout: 10))
        keep("06-tone")
        tap(app.buttons["tone.play"])
        XCTAssertTrue(app.staticTexts["tone.status"].waitForExistence(timeout: 10))
        sleep(2)
        keep("07-tone-playing")
        tab("Live")
        sleep(3)
        keep("08-live-with-tone")
        tab("Tone")
        tap(app.buttons["tone.play"])

        // Settings.
        tab("Settings")
        XCTAssertTrue(app.switches["settings.demo"].waitForExistence(timeout: 10))
        keep("09-settings")
    }

    /// The largest text sizes still lay out (checked by eye in the screenshots).
    @MainActor
    func testLargeText() {
        launch(extra: ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityL"])
        XCTAssertTrue(app.descendants(matching: .any)["live.spectrogram"].waitForExistence(timeout: 20))
        sleep(3)
        keep("10-large-live")
        tab("Chat")
        let incoming = app.descendants(matching: .any).matching(identifier: "chat.bubble.other").firstMatch
        _ = incoming.waitForExistence(timeout: 30)
        keep("11-large-chat")
        tab("Tone")
        keep("12-large-tone")
        tab("Settings")
        keep("13-large-settings")
    }

    /// Taps the empty top of the chat log (the app drops the keyboard), then swipes down if it's still up.
    @MainActor
    private func dismissKeyboard() {
        guard app.keyboards.firstMatch.exists else { return }
        let log = app.scrollViews["chat.log"]
        if log.exists {
            log.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.05)).tap()
        }
        if !app.keyboards.firstMatch.waitForNonExistence(timeout: 3), log.exists {
            log.swipeDown()
        }
        XCTAssertTrue(app.keyboards.firstMatch.waitForNonExistence(timeout: 5), "The keyboard stayed up")
    }

    @MainActor
    private func launch(extra: [String] = []) {
        app = XCUIApplication()
        app.launchArguments = ["-AudioLabSynthetic", "YES", "-AudioLabReset", "YES"] + extra
        app.launch()
    }

    @MainActor
    private func tab(_ name: String, file: StaticString = #filePath, line: UInt = #line) {
        let button = app.tabBars.buttons[name]
        if button.waitForExistence(timeout: 10) {
            button.tap()
        } else {
            tap(app.buttons[name].firstMatch, file: file, line: line)
        }
    }

    @MainActor
    private func tap(_ element: XCUIElement, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertTrue(element.waitForExistence(timeout: 15), "Missing \(element)", file: file, line: line)
        element.tap()
    }

    @MainActor
    private func wait(for element: XCUIElement, toSatisfy predicate: String, timeout: TimeInterval,
                      file: StaticString = #filePath, line: UInt = #line) {
        let expectation = XCTNSPredicateExpectation(predicate: NSPredicate(format: predicate), object: element)
        let result = XCTWaiter().wait(for: [expectation], timeout: timeout)
        XCTAssertEqual(result, .completed, "\(element) never matched \(predicate); label: \(element.label)",
                       file: file, line: line)
    }

    @MainActor
    private func keep(_ name: String) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
