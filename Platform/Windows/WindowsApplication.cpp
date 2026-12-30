#include "WindowsApplication.hpp"

#include "IRenderBackend.hpp"

#include <tchar.h>
#include <dwmapi.h>

#include "InputManager.hpp"
#include "imgui_impl_win32.h"

using namespace My;

void WindowsApplication::CreateMainWindow() {
    // get the HINSTANCE of the Console Program
    m_hInstance = GetModuleHandle(NULL);

    // this struct holds information for the window class
    WNDCLASSEX wc;

    // clear out the window class for use
    ZeroMemory(&wc, sizeof(WNDCLASSEX));

    // fill in the struct with the needed information
    wc.cbSize = sizeof(WNDCLASSEX);
    // CS_OWNDC gives each window a private DC whose pixel format persists, which
    // WGL double-buffered presentation requires; without it a recreated window's
    // SwapBuffers can return TRUE yet present nothing (Finding 4).
    wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
    wc.lpfnWndProc = m_fWindowProc;
    wc.hInstance = m_hInstance;
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)COLOR_WINDOW;
    wc.lpszClassName = _T("GameEngineFromScratch");

    // register the window class
    RegisterClassEx(&wc);

    // A recreated (RHI-switch/recovery) window restores the placement captured
    // at retirement, matching the SDL/XCB/Cocoa hosts' M4.3 contract. The
    // preserved rect is the *normal* (restored) window rect in physical pixels
    // and already includes the frame, so no adjustment terms apply.
    const bool hasPreserved =
        m_HasPreservedGeometry &&
        (m_PreservedRect.right - m_PreservedRect.left) > 0 &&
        (m_PreservedRect.bottom - m_PreservedRect.top) > 0;

    int height_adjust =
        (GetSystemMetrics(SM_CYFRAME) + GetSystemMetrics(SM_CYCAPTION) +
         GetSystemMetrics(SM_CXPADDEDBORDER));
    int width_adjust =
        (GetSystemMetrics(SM_CXFRAME) + GetSystemMetrics(SM_CXPADDEDBORDER));

    // create the window and use the result as the handle
    m_hWnd = CreateWindowEx(
        0,
        _T("GameEngineFromScratch"),            // name of the window class
        m_Config.appName,                       // title of the window
        WS_OVERLAPPEDWINDOW,                    // window style
        hasPreserved ? m_PreservedRect.left : CW_USEDEFAULT,  // x
        hasPreserved ? m_PreservedRect.top : CW_USEDEFAULT,   // y
        hasPreserved ? m_PreservedRect.right - m_PreservedRect.left
                     : m_Config.screenWidth + width_adjust,   // width
        hasPreserved ? m_PreservedRect.bottom - m_PreservedRect.top
                     : m_Config.screenHeight + height_adjust, // height
        NULL,         // we have no parent window, NULL
        NULL,         // we aren't using menus, NULL
        m_hInstance,  // application handle
        this);        // pass pointer to current object

    m_hDc = GetDC(m_hWnd);

    // display the window on the screen. A maximized host stays maximized across
    // the switch; a minimized one reappears normal because a recreated minimized
    // window never yields a non-zero framebuffer, which would stall the
    // switch-complete handshake (see RhiSwitchController::ProcessFrameBoundary).
    ShowWindow(m_hWnd, hasPreserved && m_PreservedMaximized ? SW_SHOWMAXIMIZED
                                                            : SW_SHOWNORMAL);
    // Force the window to realize and compose: a recreated (recovery) window
    // shown with SW_SHOW alone can stay un-realized for DWM, so its OpenGL
    // drawable never receives a vblank and SwapBuffers(swapInterval=1) blocks
    // forever (gray window + stalled main loop). UpdateWindow paints it and
    // SetForegroundWindow activates it so DWM composes the surface.
    UpdateWindow(m_hWnd);
    SetForegroundWindow(m_hWnd);
    // Force DWM to compose the newly (re)created window's surface before the
    // first SwapBuffers: a recovery window can otherwise present before its
    // redirection surface is realized, so SwapBuffers(swapInterval=1) waits on
    // a vblank that never arrives (gray window + intermittent stall).
    DwmFlush();
}

int WindowsApplication::InitializeGuiPlatform() {
    if (!ImGui::GetCurrentContext()) return 0;
    if (!m_hWnd || ImGui::GetIO().BackendPlatformUserData) return -1;
    if (!ImGui_ImplWin32_Init(m_hWnd)) return -1;
    ImGui_ImplWin32_EnableDpiAwareness();
    return 0;
}

void WindowsApplication::FinalizeGuiPlatform() {
    if (ImGui::GetCurrentContext() && ImGui::GetIO().BackendPlatformUserData) {
        ImGui_ImplWin32_Shutdown();
    }
}

void WindowsApplication::FinalizePlatformResources() {
    if (m_hDc) {
        ReleaseDC(m_hWnd, m_hDc);
        m_hDc = nullptr;
    }
    if (m_hWnd) {
        // Record the normal (restored) placement and maximized state so the
        // recreated window lands at the same size/position without baking in
        // maximized or off-screen (-32000) minimized bounds.
        WINDOWPLACEMENT placement{};
        placement.length = sizeof(placement);
        if (GetWindowPlacement(m_hWnd, &placement)) {
            m_PreservedRect = placement.rcNormalPosition;
            m_PreservedMaximized = placement.showCmd == SW_SHOWMAXIMIZED;
            m_HasPreservedGeometry = true;
        }
        // Discard queued messages for the retiring window so stale input
        // never reaches the recreated one. WM_PAINT regenerates until the
        // update region is validated, so validate it and bound the drain.
        MSG stale;
        int flushed = 0;
        while (flushed < 1024 &&
               PeekMessage(&stale, m_hWnd, 0, 0, PM_REMOVE)) {
            ++flushed;
            if (stale.message == WM_PAINT) {
                ValidateRect(m_hWnd, nullptr);
            }
        }
        DestroyWindow(m_hWnd);
        m_hWnd = nullptr;
    }
}

void WindowsApplication::Tick() {
    ProcessEvents();
    BaseApplication::Tick();
}

void WindowsApplication::ProcessEvents() {
    // this struct holds Windows event messages
    MSG msg;

    // we use PeekMessage instead of GetMessage here
    // because we should not block the thread at anywhere
    // except the engine execution driver module
    if (PeekMessage(&msg, NULL, 0, 0, PM_REMOVE)) {
        // translate keystroke messages into the right format
        TranslateMessage(&msg);

        // send the message to the WindowProc function
        DispatchMessage(&msg);
    }

    if (ImGui::GetCurrentContext() && ImGui::GetIO().BackendPlatformUserData) {
        ImGui_ImplWin32_NewFrame();
    }
}

void WindowsApplication::onWindowResize(int new_width, int new_height) {
    if (m_pGraphicsManager) {
        m_pGraphicsManager->ResizeCanvas(new_width, new_height);
    }
    if (m_pActiveBackend) {
        m_pActiveBackend->OnWindowResize(new_width, new_height);
    }
}

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd,
                                                             UINT msg,
                                                             WPARAM wParam,
                                                             LPARAM lParam);

// this is the main message handler for the program
LRESULT CALLBACK WindowsApplication::m_fWindowProc(HWND hWnd, UINT message,
                                                   WPARAM wParam,
                                                   LPARAM lParam) {
    LRESULT result = 0;

    WindowsApplication* pThis;
    if (message == WM_NCCREATE) {
        pThis = static_cast<WindowsApplication*>(
            reinterpret_cast<CREATESTRUCT*>(lParam)->lpCreateParams);

        SetLastError(0);
        if (!SetWindowLongPtr(hWnd, GWLP_USERDATA,
                              reinterpret_cast<LONG_PTR>(pThis))) {
            if (GetLastError() != 0) return FALSE;
        }
    } else {
        pThis = reinterpret_cast<WindowsApplication*>(
            GetWindowLongPtr(hWnd, GWLP_USERDATA));
    }

    // ImGui message handler
    result = ImGui_ImplWin32_WndProcHandler(hWnd, message, wParam, lParam);

    // sort through and find what code to run for the message given
    switch (message) {
        case WM_SIZE:
            if (pThis) {
                pThis->onWindowResize(LOWORD(lParam), HIWORD(lParam));
            }
            break;
        case WM_CHAR:
            if (pThis && pThis->m_pInputManager && wParam != 'u' && wParam != 'U') {
                pThis->m_pInputManager->AsciiKeyDown(static_cast<char>(wParam));
            }
            break;
        case WM_KEYUP:
            if (pThis && pThis->m_pInputManager) {
                switch (wParam) {
                    case VK_LEFT:
                        pThis->m_pInputManager->LeftArrowKeyUp();
                        break;
                    case VK_RIGHT:
                        pThis->m_pInputManager->RightArrowKeyUp();
                        break;
                    case VK_UP:
                        pThis->m_pInputManager->UpArrowKeyUp();
                        break;
                    case VK_DOWN:
                        pThis->m_pInputManager->DownArrowKeyUp();
                        break;
                    case 'U':
                        pThis->m_pInputManager->AsciiKeyUp('u');
                        break;

                    default:
                        break;
                }
            }
            break;
        case WM_KEYDOWN:
            if (pThis && pThis->m_pInputManager) {
                switch (wParam) {
                    case VK_LEFT:
                        pThis->m_pInputManager->LeftArrowKeyDown();
                        break;
                    case VK_RIGHT:
                        pThis->m_pInputManager->RightArrowKeyDown();
                        break;
                    case VK_UP:
                        pThis->m_pInputManager->UpArrowKeyDown();
                        break;
                    case VK_DOWN:
                        pThis->m_pInputManager->DownArrowKeyDown();
                        break;
                    case 'U':
                        if (!(lParam & (1L << 30))) pThis->m_pInputManager->AsciiKeyDown('u');
                        break;

                    default:
                        break;
                }
            }
            break;
        case WM_LBUTTONDOWN:
            if (pThis && pThis->m_pInputManager) {
                pThis->m_pInputManager->LeftMouseButtonDown();
                pThis->m_bInLeftDrag = true;
                pThis->m_iPreviousX = GET_X_LPARAM(lParam);
                pThis->m_iPreviousY = GET_Y_LPARAM(lParam);
            }
            break;
        case WM_LBUTTONUP:
            if (pThis && pThis->m_pInputManager) {
                pThis->m_pInputManager->LeftMouseButtonUp();
                pThis->m_bInLeftDrag = false;
            }
            break;
        case WM_RBUTTONDOWN:
            if (pThis && pThis->m_pInputManager) {
                pThis->m_pInputManager->RightMouseButtonDown();
                pThis->m_bInRightDrag = true;
                pThis->m_iPreviousX = GET_X_LPARAM(lParam);
                pThis->m_iPreviousY = GET_Y_LPARAM(lParam);
            }
            break;
        case WM_RBUTTONUP:
            if (pThis && pThis->m_pInputManager) {
                pThis->m_pInputManager->RightMouseButtonUp();
                pThis->m_bInRightDrag = false;
            }
            break;
        case WM_MOUSEMOVE:
            if (pThis && pThis->m_pInputManager) {
                int pos_x = GET_X_LPARAM(lParam);
                int pos_y = GET_Y_LPARAM(lParam);
                if (pThis->m_bInLeftDrag) {
                    pThis->m_pInputManager->LeftMouseDrag(
                        pos_x - pThis->m_iPreviousX,
                        pos_y - pThis->m_iPreviousY);
                } else if (pThis->m_bInRightDrag) {
                    pThis->m_pInputManager->RightMouseDrag(
                        pos_x - pThis->m_iPreviousX,
                        pos_y - pThis->m_iPreviousY);
                }
            }
            break;
        case WM_MOUSEWHEEL:
            if (pThis && pThis->m_pInputManager) {
                auto fwKeys = GET_KEYSTATE_WPARAM(wParam);
                auto yDelta = GET_WHEEL_DELTA_WPARAM(wParam) * WHEEL_DELTA;
                pThis->m_pInputManager->RightMouseDrag(0, yDelta);
            }
            break;
        case WM_MOUSEHWHEEL:
            if (pThis && pThis->m_pInputManager) {
                auto fwKeys = GET_KEYSTATE_WPARAM(wParam);
                auto xDelta = GET_WHEEL_DELTA_WPARAM(wParam) * WHEEL_DELTA;
                pThis->m_pInputManager->RightMouseDrag(xDelta, 0);
            }
            break;
        // this message is read when the window is closed
        case WM_CLOSE: {
            // close the application entirely
            if (pThis) {
                pThis->m_bQuit = true;
            }

            return 0;
        } break;
        default:;
    }
    result = DefWindowProc(hWnd, message, wParam, lParam);

    return result;
}

void WindowsApplication::GetFramebufferSize(uint32_t& width, uint32_t& height) {
    RECT rect;
    GetClientRect(m_hWnd, &rect);

    width = rect.right - rect.left;
    height = rect.bottom - rect.top;
}
