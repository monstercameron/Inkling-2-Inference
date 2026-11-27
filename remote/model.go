package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"inkling-studio/internal/backend"
)

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type laptopModel struct{ supervisor *backend.Supervisor }

func (m laptopModel) ready(ctx context.Context, progress func(string)) error {
	s := m.supervisor
	snap, err := s.FetchStatus(ctx)
	if err != nil {
		progress("Starting the laptop server…")
		if _, err := s.EnsureRunning(ctx); err != nil {
			return fmt.Errorf("start inference server: %w", err)
		}
		snap, err = s.FetchStatus(ctx)
		if err != nil {
			return err
		}
	}
	for {
		switch snap.State {
		case "loaded":
			return nil
		case "unloaded", "error":
			progress("Loading the model on your laptop…")
			if err := s.LoadModel(ctx); err != nil {
				// Studio can start its own load between the status check and ours.
				current, statusErr := s.FetchStatus(ctx)
				if statusErr != nil || current.State != "loaded" {
					return err
				}
			}
			return nil
		case "loading", "unloading":
			progress("Waiting for the model…")
		default:
			return fmt.Errorf("unexpected model state %q", snap.State)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Second):
		}
		snap, err = s.FetchStatus(ctx)
		if err != nil {
			return err
		}
	}
}

func (m laptopModel) generate(ctx context.Context, messages []message, progress, appendText func(string)) error {
	if err := m.ready(ctx, progress); err != nil {
		return err
	}
	progress("Waiting for Inkling…")
	body, err := json.Marshal(map[string]any{
		"model": "inkling-2-mini", "messages": messages, "stream": true,
		"tool_choice": "none", "response_format": map[string]string{"type": "text"},
		"reasoning_effort": "none", "max_tokens": 2048,
	})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.supervisor.BaseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("chat completion returned HTTP %d", resp.StatusCode)
	}
	return readCompletion(resp.Body, appendText)
}

func readCompletion(r io.Reader, appendText func(string)) error {
	lines := bufio.NewScanner(r)
	lines.Buffer(make([]byte, 4096), 1<<20)
	hasText := false
	for lines.Scan() {
		data, ok := strings.CutPrefix(lines.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			if !hasText {
				return errors.New("model returned an empty reply")
			}
			return nil
		}
		var event struct {
			Error   *json.RawMessage `json:"error"`
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			return err
		}
		if event.Error != nil {
			return errors.New("inference engine reported a generation error")
		}
		for _, choice := range event.Choices {
			if choice.Delta.Content != "" {
				hasText = true
				appendText(choice.Delta.Content)
			}
		}
	}
	if err := lines.Err(); err != nil {
		return err
	}
	return io.ErrUnexpectedEOF
}
